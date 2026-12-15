// Word Error Rate (WER) and Character Error Rate (CER) sequence metrics with
// explicit normalization, tokenization/grapheme segmentation, finite empty-ref
// policies, O(min(m, n)) two-row (cost, S, D, I) DP, and corpus micro-averaging.
module eval

import base.errors
import codec.text

// TextNormMode selects explicit text normalization before WER/CER segmentation.
// Zero value .unset fails closed.
pub enum TextNormMode {
	unset
	none
	ascii_lower
	nfc
	nfc_ascii_lower
}

// WordSplitMode selects explicit word boundary splitting for WER.
// Zero value .unset fails closed.
pub enum WordSplitMode {
	unset
	ascii_whitespace
	unicode_whitespace
}

// CharUnitMode selects explicit character unit segmentation for CER.
// Zero value .unset fails closed.
pub enum CharUnitMode {
	unset
	codepoints
	graphemes
}

// EmptyRefPolicy defines finite, explicit handling when reference has zero units.
// Zero value .unset fails closed (never emits +Inf or NaN).
pub enum EmptyRefPolicy {
	unset
	reject
	zero_if_both_empty_else_reject
	zero_if_both_empty_else_one
}

// WerConfig configures normalization, word splitting, Unicode profile, empty-reference
// handling, and strict input/token ceilings for WER evaluation.
pub struct WerConfig {
pub:
	norm_mode        TextNormMode
	word_split       WordSplitMode
	unicode_profile  text.UnicodeProfile
	empty_ref_policy EmptyRefPolicy
	max_input_bytes  int
	max_tokens       int
}

// CerConfig configures normalization, character unit mode, Unicode profile,
// empty-reference handling, and strict input/unit ceilings for CER evaluation.
pub struct CerConfig {
pub:
	norm_mode        TextNormMode
	char_unit        CharUnitMode
	unicode_profile  text.UnicodeProfile
	empty_ref_policy EmptyRefPolicy
	max_input_bytes  int
	max_units        int
}

// EditCounts records exact Levenshtein operation counts from reference to hypothesis.
// Invariants: edits == substitutions + deletions + insertions, and
// ref_len - deletions + insertions == hyp_len.
pub struct EditCounts {
pub:
	substitutions int
	deletions     int
	insertions    int
	edits         int
	ref_len       int
	hyp_len       int
}

// ErrorRateResult holds a single pair's finite WER/CER rate and exact edit counts.
// empty_ref_mismatch is true iff ref_len == 0 && hyp_len > 0 under .zero_if_both_empty_else_one.
pub struct ErrorRateResult {
pub:
	rate               f64
	counts             EditCounts
	empty_ref_mismatch bool
}

// CorpusErrorRateResult holds micro-averaged corpus WER/CER totals:
// rate = total_edits / total_ref_units (never macro mean of per-sentence rates).
pub struct CorpusErrorRateResult {
pub:
	rate               f64
	pair_count         int
	substitutions      u64
	deletions          u64
	insertions         u64
	total_edits        u64
	total_ref_units    u64
	total_hyp_units    u64
	empty_ref_mismatch bool
}

// CorpusErrorRate accumulates exact corpus edit counts across pairs for micro-averaged WER/CER.
pub struct CorpusErrorRate {
mut:
	initialized     bool
	pair_count      int
	substitutions   u64
	deletions       u64
	insertions      u64
	total_edits     u64
	total_ref_units u64
	total_hyp_units u64
}

struct UnitSpan {
	start int
	end   int
}

struct DpCell {
	cost int
	sub  int
	del  int
	ins  int
}

struct NormTextBuf {
	raw        string
	owned_text text.OwnedText
	owned_buf  []u8
	use_owned  int // 0 = raw, 1 = owned_text, 2 = owned_buf
}

fn (b NormTextBuf) as_view() !text.TextView {
	if b.use_owned == 1 {
		return b.owned_text.as_view()
	}
	if b.use_owned == 2 {
		return text.view_bytes(b.owned_buf)
	}
	return text.view(b.raw)
}

fn (mut b NormTextBuf) destroy() {
	if b.use_owned == 1 {
		b.owned_text.destroy()
	} else if b.use_owned == 2 && b.owned_buf.cap > 0 {
		unsafe { b.owned_buf.free() }
	}
	b = NormTextBuf{}
}

// validate verifies all WerConfig enums, Unicode profile, and positive ceilings.
pub fn (c WerConfig) validate() ! {
	if c.norm_mode == .unset || c.word_split == .unset || c.empty_ref_policy == .unset
		|| c.max_input_bytes <= 0 || c.max_tokens <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid wer config')
	}
	c.unicode_profile.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'wer unicode_profile must not be unset')
	}
}

// validate verifies all CerConfig enums, Unicode profile, and positive ceilings.
pub fn (c CerConfig) validate() ! {
	if c.norm_mode == .unset || c.char_unit == .unset || c.empty_ref_policy == .unset
		|| c.max_input_bytes <= 0 || c.max_units <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid cer config')
	}
	c.unicode_profile.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'cer unicode_profile must not be unset')
	}
}

fn normalize_input_text(input string, mode TextNormMode, profile text.UnicodeProfile, max_input_bytes int) !NormTextBuf {
	if input.len > max_input_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'input text exceeds max_input_bytes')
	}
	tv := text.view(input) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'input text is invalid utf-8')
	}
	match mode {
		.none {
			return NormTextBuf{
				raw:       input
				use_owned: 0
			}
		}
		.ascii_lower {
			if input == '' {
				return NormTextBuf{
					raw:       ''
					use_owned: 0
				}
			}
			mut buf := []u8{len: input.len, cap: input.len}
			unsafe { buf.flags.set(.noslices) }
			for i := 0; i < input.len; i++ {
				b := input[i]
				buf[i] = if b >= `A` && b <= `Z` { b + 32 } else { b }
			}
			return NormTextBuf{
				owned_buf: buf
				use_owned: 2
			}
		}
		.nfc, .nfc_ascii_lower {
			max_out := if u64(max_input_bytes) > (u64(max_int) - u64(64)) / u64(4) {
				u64(max_int)
			} else {
				u64(max_input_bytes) * u64(4) + u64(64)
			}
			limits := text.TextLimits{
				max_output_bytes:  max_out
				max_combining_run: 128
			}
			if mode == .nfc {
				norm := text.normalize_with_profile(tv, .nfc, profile, limits) or {
					code := errors.code_of(err)
					errors.destroy_error(err)
					if code == text.err_limit_exceeded || code == text.err_combining_run_exceeded {
						return errors.new_literal(err_limit_exceeded, .limit_exceeded,
							'normalized text exceeds limits')
					}
					return errors.new_literal(err_invalid_input, .invalid_input, 'text normalization failed')
				}
				return NormTextBuf{
					owned_text: norm
					use_owned:  1
				}
			}
			if input == '' {
				return NormTextBuf{
					raw:       ''
					use_owned: 0
				}
			}
			// Canonical-equivalence-preserving NFD -> ASCII lower -> NFC:
			// maps 'É', 'E\u0301' identically to 'é', and '\u212A' (Kelvin) / 'K' identically to 'k'.
			mut nfd := text.normalize_with_profile(tv, .nfd, profile, limits) or {
				code := errors.code_of(err)
				errors.destroy_error(err)
				if code == text.err_limit_exceeded || code == text.err_combining_run_exceeded {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'normalized text exceeds limits')
				}
				return errors.new_literal(err_invalid_input, .invalid_input, 'text nfd normalization failed')
			}
			defer {
				nfd.destroy()
			}
			nfd_tv := nfd.as_view() or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_input, .invalid_input, 'failed to view nfd text')
			}
			nfd_bytes := nfd_tv.as_bytes()
			if nfd_bytes.len == 0 {
				return NormTextBuf{
					raw:       ''
					use_owned: 0
				}
			}
			mut lowered := []u8{len: nfd_bytes.len, cap: nfd_bytes.len}
			unsafe { lowered.flags.set(.noslices) }
			defer {
				unsafe { lowered.free() }
			}
			for i := 0; i < nfd_bytes.len; i++ {
				b := nfd_bytes[i]
				lowered[i] = if b >= `A` && b <= `Z` { b + 32 } else { b }
			}
			ltv := text.view_bytes(lowered) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_input, .invalid_input, 'invalid lowered utf-8')
			}
			norm := text.normalize_with_profile(ltv, .nfc, profile, limits) or {
				code := errors.code_of(err)
				errors.destroy_error(err)
				if code == text.err_limit_exceeded || code == text.err_combining_run_exceeded {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'normalized text exceeds limits')
				}
				return errors.new_literal(err_invalid_input, .invalid_input, 'text normalization failed')
			}
			return NormTextBuf{
				owned_text: norm
				use_owned:  1
			}
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'text norm_mode must not be unset')
		}
	}
}

@[inline]
fn is_ascii_ws(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == 0x0b || b == 0x0c
}

@[inline]
fn is_unicode_ws(cp u32) bool {
	if cp <= 0x20 {
		return cp == 0x20 || (cp >= 0x09 && cp <= 0x0d)
	}
	if cp == 0x0085 || cp == 0x00a0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029
		|| cp == 0x202f || cp == 0x205f || cp == 0x3000 {
		return true
	}
	return cp >= 0x2000 && cp <= 0x200a
}

fn segment_words(tv text.TextView, mode WordSplitMode, max_tokens int) ![]UnitSpan {
	raw := tv.as_bytes()
	if raw.len == 0 {
		return []UnitSpan{}
	}
	// Count tokens in a zero-alloc pass first to pre-size exact capacity under -gc none.
	mut count := 0
	if mode == .ascii_whitespace {
		mut in_word := false
		for i := 0; i < raw.len; i++ {
			if is_ascii_ws(raw[i]) {
				in_word = false
			} else if !in_word {
				in_word = true
				count++
				if count > max_tokens {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'word count exceeds max_tokens')
				}
			}
		}
		if count == 0 {
			return []UnitSpan{}
		}
		mut spans := []UnitSpan{len: count, cap: count}
		unsafe { spans.flags.set(.noslices) }
		mut idx := 0
		mut start := -1
		for i := 0; i < raw.len; i++ {
			if is_ascii_ws(raw[i]) {
				if start >= 0 {
					spans[idx] = UnitSpan{
						start: start
						end:   i
					}
					idx++
					start = -1
				}
			} else if start < 0 {
				start = i
			}
		}
		if start >= 0 {
			spans[idx] = UnitSpan{
				start: start
				end:   raw.len
			}
		}
		return spans
	}
	mut it1 := tv.codepoints()
	mut in_word := false
	for {
		cp := it1.next() or { break }
		if is_unicode_ws(cp.cp) {
			in_word = false
		} else if !in_word {
			in_word = true
			count++
			if count > max_tokens {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'word count exceeds max_tokens')
			}
		}
	}
	if count == 0 {
		return []UnitSpan{}
	}
	mut spans := []UnitSpan{len: count, cap: count}
	unsafe { spans.flags.set(.noslices) }
	mut it2 := tv.codepoints()
	mut idx := 0
	mut start := -1
	mut last_end := 0
	for {
		cp := it2.next() or { break }
		if is_unicode_ws(cp.cp) {
			if start >= 0 {
				spans[idx] = UnitSpan{
					start: start
					end:   last_end
				}
				idx++
				start = -1
			}
		} else {
			if start < 0 {
				start = cp.start
			}
			last_end = cp.end
		}
	}
	if start >= 0 {
		spans[idx] = UnitSpan{
			start: start
			end:   last_end
		}
	}
	return spans
}

fn segment_chars(tv text.TextView, unit CharUnitMode, profile text.UnicodeProfile, max_units int) ![]UnitSpan {
	if tv.byte_len() == 0 {
		return []UnitSpan{}
	}
	mut count := 0
	if unit == .codepoints {
		mut it1 := tv.codepoints()
		for {
			_ = it1.next() or { break }
			count++
			if count > max_units {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'character unit count exceeds max_units')
			}
		}
		mut spans := []UnitSpan{len: count, cap: count}
		unsafe { spans.flags.set(.noslices) }
		mut it2 := tv.codepoints()
		mut idx := 0
		for {
			cp := it2.next() or { break }
			spans[idx] = UnitSpan{
				start: cp.start
				end:   cp.end
			}
			idx++
		}
		return spans
	}
	mut git1 := tv.graphemes_with_profile(profile) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid grapheme unicode profile')
	}
	for {
		_ = git1.next() or { break }
		count++
		if count > max_units {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'grapheme unit count exceeds max_units')
		}
	}
	mut spans := []UnitSpan{len: count, cap: count}
	unsafe { spans.flags.set(.noslices) }
	mut git2 := tv.graphemes_with_profile(profile) or {
		unsafe { spans.free() }
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid grapheme unicode profile')
	}
	mut idx := 0
	for {
		g := git2.next() or { break }
		spans[idx] = UnitSpan{
			start: g.start
			end:   g.end
		}
		idx++
	}
	return spans
}

@[inline]
fn spans_equal(ref_bytes []u8, r UnitSpan, hyp_bytes []u8, h UnitSpan) bool {
	rlen := r.end - r.start
	if rlen != h.end - h.start {
		return false
	}
	for k := 0; k < rlen; k++ {
		if ref_bytes[r.start + k] != hyp_bytes[h.start + k] {
			return false
		}
	}
	return true
}

// Deterministic, translation-invariant lexicographic tie-break over (cost, del, ins, sub).
// Guarantees identical (S, D, I) across full-matrix Wagner-Fischer, row-major, and
// column-major two-row DP regardless of which sequence is shorter.
@[inline]
fn dp_cell_better(a DpCell, b DpCell) bool {
	if a.cost != b.cost {
		return a.cost < b.cost
	}
	if a.del != b.del {
		return a.del < b.del
	}
	if a.ins != b.ins {
		return a.ins < b.ins
	}
	return a.sub < b.sub
}

@[inline]
fn best_of_three(a DpCell, b DpCell, c DpCell) DpCell {
	mut best := a
	if dp_cell_better(b, best) {
		best = b
	}
	if dp_cell_better(c, best) {
		best = c
	}
	return best
}

fn span_edit_counts(ref_bytes []u8, ref_spans []UnitSpan, hyp_bytes []u8, hyp_spans []UnitSpan) EditCounts {
	m := ref_spans.len
	n := hyp_spans.len
	mut prefix := 0
	min_mn := if m < n { m } else { n }
	for prefix < min_mn && spans_equal(ref_bytes, ref_spans[prefix], hyp_bytes, hyp_spans[prefix]) {
		prefix++
	}
	rem_m0 := m - prefix
	rem_n0 := n - prefix
	min_rem := if rem_m0 < rem_n0 { rem_m0 } else { rem_n0 }
	mut suffix := 0
	for suffix < min_rem
		&& spans_equal(ref_bytes, ref_spans[m - 1 - suffix], hyp_bytes, hyp_spans[n - 1 - suffix]) {
		suffix++
	}
	rem_m := rem_m0 - suffix
	rem_n := rem_n0 - suffix
	if rem_m == 0 && rem_n == 0 {
		return EditCounts{
			ref_len: m
			hyp_len: n
		}
	}
	if rem_m == 0 {
		return EditCounts{
			insertions: rem_n
			edits:      rem_n
			ref_len:    m
			hyp_len:    n
		}
	}
	if rem_n == 0 {
		return EditCounts{
			deletions: rem_m
			edits:     rem_m
			ref_len:   m
			hyp_len:   n
		}
	}
	// Single-row DP sized to O(min(rem_m, rem_n)), preserving exact ref->hyp direction.
	if rem_m >= rem_n {
		row_len := rem_n + 1
		mut row := []DpCell{len: row_len, cap: row_len}
		unsafe { row.flags.set(.noslices) }
		defer {
			unsafe { row.free() }
		}
		for j := 0; j <= rem_n; j++ {
			row[j] = DpCell{
				cost: j
				ins:  j
			}
		}
		for i := 1; i <= rem_m; i++ {
			mut prev_diag := row[0]
			row[0] = DpCell{
				cost: i
				del:  i
			}
			rs := ref_spans[prefix + i - 1]
			for j := 1; j <= rem_n; j++ {
				saved := row[j]
				hs := hyp_spans[prefix + j - 1]
				diag_c := if spans_equal(ref_bytes, rs, hyp_bytes, hs) {
					prev_diag
				} else {
					DpCell{
						cost: prev_diag.cost + 1
						sub:  prev_diag.sub + 1
						del:  prev_diag.del
						ins:  prev_diag.ins
					}
				}
				del_c := DpCell{
					cost: saved.cost + 1
					sub:  saved.sub
					del:  saved.del + 1
					ins:  saved.ins
				}
				l := row[j - 1]
				ins_c := DpCell{
					cost: l.cost + 1
					sub:  l.sub
					del:  l.del
					ins:  l.ins + 1
				}
				row[j] = best_of_three(diag_c, del_c, ins_c)
				prev_diag = saved
			}
		}
		fin := row[rem_n]
		return EditCounts{
			substitutions: fin.sub
			deletions:     fin.del
			insertions:    fin.ins
			edits:         fin.cost
			ref_len:       m
			hyp_len:       n
		}
	}
	// Column-major sweep when rem_m < rem_n: saved=row[i] is (i, j-1) -> INSERT, row[i-1] is (i-1, j) -> DELETE.
	row_len := rem_m + 1
	mut row := []DpCell{len: row_len, cap: row_len}
	unsafe { row.flags.set(.noslices) }
	defer {
		unsafe { row.free() }
	}
	for i := 0; i <= rem_m; i++ {
		row[i] = DpCell{
			cost: i
			del:  i
		}
	}
	for j := 1; j <= rem_n; j++ {
		mut prev_diag := row[0]
		row[0] = DpCell{
			cost: j
			ins:  j
		}
		hs := hyp_spans[prefix + j - 1]
		for i := 1; i <= rem_m; i++ {
			saved := row[i]
			rs := ref_spans[prefix + i - 1]
			diag_c := if spans_equal(ref_bytes, rs, hyp_bytes, hs) {
				prev_diag
			} else {
				DpCell{
					cost: prev_diag.cost + 1
					sub:  prev_diag.sub + 1
					del:  prev_diag.del
					ins:  prev_diag.ins
				}
			}
			u := row[i - 1]
			del_c := DpCell{
				cost: u.cost + 1
				sub:  u.sub
				del:  u.del + 1
				ins:  u.ins
			}
			ins_c := DpCell{
				cost: saved.cost + 1
				sub:  saved.sub
				del:  saved.del
				ins:  saved.ins + 1
			}
			row[i] = best_of_three(diag_c, del_c, ins_c)
			prev_diag = saved
		}
	}
	fin := row[rem_m]
	return EditCounts{
		substitutions: fin.sub
		deletions:     fin.del
		insertions:    fin.ins
		edits:         fin.cost
		ref_len:       m
		hyp_len:       n
	}
}

fn finalize_error_rate(edits u64, ref_units u64, policy EmptyRefPolicy) !(f64, bool) {
	if policy == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'empty_ref_policy must not be unset')
	}
	if ref_units > 0 {
		return f64(edits) / f64(ref_units), false
	}
	match policy {
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'empty_ref_policy must not be unset')
		}
		.reject {
			return errors.new_literal(err_invalid_input, .invalid_input, 'empty reference rejected by policy')
		}
		.zero_if_both_empty_else_reject {
			if edits == 0 {
				return 0.0, false
			}
			return errors.new_literal(err_invalid_input, .invalid_input, 'non-empty hypothesis with empty reference rejected by policy')
		}
		.zero_if_both_empty_else_one {
			if edits == 0 {
				return 0.0, false
			}
			return 1.0, true
		}
	}
}

// sequence_edit_counts computes exact (S, D, I) Levenshtein edit counts between
// caller-tokenized string sequences in O(min(m, n)) memory.
pub fn sequence_edit_counts(ref_tokens []string, hyp_tokens []string, max_units int) !EditCounts {
	if max_units <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_units must be positive')
	}
	if ref_tokens.len > max_units || hyp_tokens.len > max_units {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'sequence length exceeds max_units')
	}
	m := ref_tokens.len
	n := hyp_tokens.len
	mut prefix := 0
	min_mn := if m < n { m } else { n }
	for prefix < min_mn && ref_tokens[prefix] == hyp_tokens[prefix] {
		prefix++
	}
	rem_m0 := m - prefix
	rem_n0 := n - prefix
	min_rem := if rem_m0 < rem_n0 { rem_m0 } else { rem_n0 }
	mut suffix := 0
	for suffix < min_rem && ref_tokens[m - 1 - suffix] == hyp_tokens[n - 1 - suffix] {
		suffix++
	}
	rem_m := rem_m0 - suffix
	rem_n := rem_n0 - suffix
	if rem_m == 0 && rem_n == 0 {
		return EditCounts{
			ref_len: m
			hyp_len: n
		}
	}
	if rem_m == 0 {
		return EditCounts{
			insertions: rem_n
			edits:      rem_n
			ref_len:    m
			hyp_len:    n
		}
	}
	if rem_n == 0 {
		return EditCounts{
			deletions: rem_m
			edits:     rem_m
			ref_len:   m
			hyp_len:   n
		}
	}
	if rem_m >= rem_n {
		row_len := rem_n + 1
		mut row := []DpCell{len: row_len, cap: row_len}
		unsafe { row.flags.set(.noslices) }
		defer {
			unsafe { row.free() }
		}
		for j := 0; j <= rem_n; j++ {
			row[j] = DpCell{
				cost: j
				ins:  j
			}
		}
		for i := 1; i <= rem_m; i++ {
			mut prev_diag := row[0]
			row[0] = DpCell{
				cost: i
				del:  i
			}
			rt := ref_tokens[prefix + i - 1]
			for j := 1; j <= rem_n; j++ {
				saved := row[j]
				diag_c := if rt == hyp_tokens[prefix + j - 1] {
					prev_diag
				} else {
					DpCell{
						cost: prev_diag.cost + 1
						sub:  prev_diag.sub + 1
						del:  prev_diag.del
						ins:  prev_diag.ins
					}
				}
				del_c := DpCell{
					cost: saved.cost + 1
					sub:  saved.sub
					del:  saved.del + 1
					ins:  saved.ins
				}
				l := row[j - 1]
				ins_c := DpCell{
					cost: l.cost + 1
					sub:  l.sub
					del:  l.del
					ins:  l.ins + 1
				}
				row[j] = best_of_three(diag_c, del_c, ins_c)
				prev_diag = saved
			}
		}
		fin := row[rem_n]
		return EditCounts{
			substitutions: fin.sub
			deletions:     fin.del
			insertions:    fin.ins
			edits:         fin.cost
			ref_len:       m
			hyp_len:       n
		}
	}
	row_len := rem_m + 1
	mut row := []DpCell{len: row_len, cap: row_len}
	unsafe { row.flags.set(.noslices) }
	defer {
		unsafe { row.free() }
	}
	for i := 0; i <= rem_m; i++ {
		row[i] = DpCell{
			cost: i
			del:  i
		}
	}
	for j := 1; j <= rem_n; j++ {
		mut prev_diag := row[0]
		row[0] = DpCell{
			cost: j
			ins:  j
		}
		ht := hyp_tokens[prefix + j - 1]
		for i := 1; i <= rem_m; i++ {
			saved := row[i]
			diag_c := if ref_tokens[prefix + i - 1] == ht {
				prev_diag
			} else {
				DpCell{
					cost: prev_diag.cost + 1
					sub:  prev_diag.sub + 1
					del:  prev_diag.del
					ins:  prev_diag.ins
				}
			}
			u := row[i - 1]
			del_c := DpCell{
				cost: u.cost + 1
				sub:  u.sub
				del:  u.del + 1
				ins:  u.ins
			}
			ins_c := DpCell{
				cost: saved.cost + 1
				sub:  saved.sub
				del:  saved.del
				ins:  saved.ins + 1
			}
			row[i] = best_of_three(diag_c, del_c, ins_c)
			prev_diag = saved
		}
	}
	fin := row[rem_m]
	return EditCounts{
		substitutions: fin.sub
		deletions:     fin.del
		insertions:    fin.ins
		edits:         fin.cost
		ref_len:       m
		hyp_len:       n
	}
}

fn wer_counts_only(reference string, hypothesis string, cfg WerConfig) !EditCounts {
	cfg.validate()!
	mut ref_buf := normalize_input_text(reference, cfg.norm_mode, cfg.unicode_profile,
		cfg.max_input_bytes)!
	defer {
		ref_buf.destroy()
	}
	mut hyp_buf := normalize_input_text(hypothesis, cfg.norm_mode, cfg.unicode_profile,
		cfg.max_input_bytes)!
	defer {
		hyp_buf.destroy()
	}
	ref_tv := ref_buf.as_view() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid normalized reference utf-8')
	}
	hyp_tv := hyp_buf.as_view() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid normalized hypothesis utf-8')
	}
	ref_spans := segment_words(ref_tv, cfg.word_split, cfg.max_tokens)!
	defer {
		if ref_spans.cap > 0 {
			unsafe { ref_spans.free() }
		}
	}
	hyp_spans := segment_words(hyp_tv, cfg.word_split, cfg.max_tokens)!
	defer {
		if hyp_spans.cap > 0 {
			unsafe { hyp_spans.free() }
		}
	}
	return span_edit_counts(ref_tv.as_bytes(), ref_spans, hyp_tv.as_bytes(), hyp_spans)
}

fn cer_counts_only(reference string, hypothesis string, cfg CerConfig) !EditCounts {
	cfg.validate()!
	mut ref_buf := normalize_input_text(reference, cfg.norm_mode, cfg.unicode_profile,
		cfg.max_input_bytes)!
	defer {
		ref_buf.destroy()
	}
	mut hyp_buf := normalize_input_text(hypothesis, cfg.norm_mode, cfg.unicode_profile,
		cfg.max_input_bytes)!
	defer {
		hyp_buf.destroy()
	}
	ref_tv := ref_buf.as_view() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid normalized reference utf-8')
	}
	hyp_tv := hyp_buf.as_view() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid normalized hypothesis utf-8')
	}
	ref_spans := segment_chars(ref_tv, cfg.char_unit, cfg.unicode_profile, cfg.max_units)!
	defer {
		if ref_spans.cap > 0 {
			unsafe { ref_spans.free() }
		}
	}
	hyp_spans := segment_chars(hyp_tv, cfg.char_unit, cfg.unicode_profile, cfg.max_units)!
	defer {
		if hyp_spans.cap > 0 {
			unsafe { hyp_spans.free() }
		}
	}
	return span_edit_counts(ref_tv.as_bytes(), ref_spans, hyp_tv.as_bytes(), hyp_spans)
}

// compute_wer computes Word Error Rate between reference and hypothesis under cfg.
pub fn compute_wer(reference string, hypothesis string, cfg WerConfig) !ErrorRateResult {
	counts := wer_counts_only(reference, hypothesis, cfg)!
	rate, empty_mismatch := finalize_error_rate(u64(counts.edits), u64(counts.ref_len),
		cfg.empty_ref_policy)!
	return ErrorRateResult{
		rate:               rate
		counts:             counts
		empty_ref_mismatch: empty_mismatch
	}
}

// compute_cer computes Character Error Rate between reference and hypothesis under cfg.
pub fn compute_cer(reference string, hypothesis string, cfg CerConfig) !ErrorRateResult {
	counts := cer_counts_only(reference, hypothesis, cfg)!
	rate, empty_mismatch := finalize_error_rate(u64(counts.edits), u64(counts.ref_len),
		cfg.empty_ref_policy)!
	return ErrorRateResult{
		rate:               rate
		counts:             counts
		empty_ref_mismatch: empty_mismatch
	}
}

fn checked_add_u64_eval(a u64, b u64) !u64 {
	if b > max_u64 - a {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'corpus error rate accumulator overflow')
	}
	return a + b
}

// new_corpus_error_rate constructs an initialized micro-averaging CorpusErrorRate accumulator.
pub fn new_corpus_error_rate() CorpusErrorRate {
	return CorpusErrorRate{
		initialized: true
	}
}

// is_valid reports whether CorpusErrorRate is initialized.
pub fn (c &CorpusErrorRate) is_valid() bool {
	return c.initialized
}

// pair_count returns the number of accumulated pairs.
pub fn (c &CorpusErrorRate) pair_count() int {
	return c.pair_count
}

// total_edits returns the cumulative Levenshtein edits across all added pairs.
pub fn (c &CorpusErrorRate) total_edits() u64 {
	return c.total_edits
}

// total_ref_units returns the cumulative reference unit length across all added pairs.
pub fn (c &CorpusErrorRate) total_ref_units() u64 {
	return c.total_ref_units
}

// total_hyp_units returns the cumulative hypothesis unit length across all added pairs.
pub fn (c &CorpusErrorRate) total_hyp_units() u64 {
	return c.total_hyp_units
}

// add_counts atomically accumulates validated EditCounts into CorpusErrorRate.
pub fn (mut c CorpusErrorRate) add_counts(counts EditCounts) ! {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'corpus error rate is uninitialized')
	}
	if counts.substitutions < 0 || counts.deletions < 0 || counts.insertions < 0
		|| counts.edits < 0 || counts.ref_len < 0 || counts.hyp_len < 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid edit counts')
	}
	if counts.deletions > counts.ref_len || counts.insertions > counts.hyp_len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'deletions or insertions exceed sequence lengths')
	}
	aligned_ref := counts.ref_len - counts.deletions
	aligned_hyp := counts.hyp_len - counts.insertions
	if aligned_ref != aligned_hyp || counts.substitutions > aligned_ref {
		return errors.new_literal(err_invalid_input, .invalid_input, 'inconsistent alignment edit counts')
	}
	max_len := if counts.ref_len > counts.hyp_len { counts.ref_len } else { counts.hyp_len }
	if counts.edits > max_len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'edits exceed maximum Levenshtein distance')
	}
	sum_sd := checked_add_u64_eval(u64(counts.substitutions), u64(counts.deletions)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'edit counts sum overflow')
	}
	sum_ops := checked_add_u64_eval(sum_sd, u64(counts.insertions)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'edit counts sum overflow')
	}
	if u64(counts.edits) != sum_ops {
		return errors.new_literal(err_invalid_input, .invalid_input, 'inconsistent edit counts')
	}
	if c.pair_count == max_int {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'corpus pair count overflow')
	}
	next_sub := checked_add_u64_eval(c.substitutions, u64(counts.substitutions))!
	next_del := checked_add_u64_eval(c.deletions, u64(counts.deletions))!
	next_ins := checked_add_u64_eval(c.insertions, u64(counts.insertions))!
	next_edits := checked_add_u64_eval(c.total_edits, u64(counts.edits))!
	next_ref := checked_add_u64_eval(c.total_ref_units, u64(counts.ref_len))!
	next_hyp := checked_add_u64_eval(c.total_hyp_units, u64(counts.hyp_len))!
	c.pair_count++
	c.substitutions = next_sub
	c.deletions = next_del
	c.insertions = next_ins
	c.total_edits = next_edits
	c.total_ref_units = next_ref
	c.total_hyp_units = next_hyp
}

// add_wer evaluates one pair under cfg and atomically adds its counts to CorpusErrorRate.
pub fn (mut c CorpusErrorRate) add_wer(reference string, hypothesis string, cfg WerConfig) !ErrorRateResult {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'corpus error rate is uninitialized')
	}
	res := compute_wer(reference, hypothesis, cfg)!
	c.add_counts(res.counts)!
	return res
}

// add_cer evaluates one pair under cfg and atomically adds its counts to CorpusErrorRate.
pub fn (mut c CorpusErrorRate) add_cer(reference string, hypothesis string, cfg CerConfig) !ErrorRateResult {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'corpus error rate is uninitialized')
	}
	res := compute_cer(reference, hypothesis, cfg)!
	c.add_counts(res.counts)!
	return res
}

// rate computes the micro-averaged corpus error rate (total_edits / total_ref_units)
// using empty_ref_policy when total_ref_units == 0.
pub fn (c &CorpusErrorRate) rate(empty_ref_policy EmptyRefPolicy) !f64 {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'corpus error rate is uninitialized')
	}
	if c.pair_count == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'corpus error rate has no pairs')
	}
	r, _ := finalize_error_rate(c.total_edits, c.total_ref_units, empty_ref_policy)!
	return r
}

// result returns the full micro-averaged CorpusErrorRateResult snapshot.
pub fn (c &CorpusErrorRate) result(empty_ref_policy EmptyRefPolicy) !CorpusErrorRateResult {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'corpus error rate is uninitialized')
	}
	if c.pair_count == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'corpus error rate has no pairs')
	}
	r, empty_mismatch := finalize_error_rate(c.total_edits, c.total_ref_units, empty_ref_policy)!
	return CorpusErrorRateResult{
		rate:               r
		pair_count:         c.pair_count
		substitutions:      c.substitutions
		deletions:          c.deletions
		insertions:         c.insertions
		total_edits:        c.total_edits
		total_ref_units:    c.total_ref_units
		total_hyp_units:    c.total_hyp_units
		empty_ref_mismatch: empty_mismatch
	}
}

// destroy resets CorpusErrorRate state idempotently under -gc none.
pub fn (mut c CorpusErrorRate) destroy() {
	c.initialized = false
	c = CorpusErrorRate{}
}

// compute_corpus_wer computes micro-averaged WER across aligned reference/hypothesis slices.
pub fn compute_corpus_wer(references []string, hypotheses []string, cfg WerConfig) !CorpusErrorRateResult {
	cfg.validate()!
	if references.len == 0 || references.len != hypotheses.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'corpus references and hypotheses must be non-empty and equal length')
	}
	mut acc := new_corpus_error_rate()
	defer {
		acc.destroy()
	}
	for i := 0; i < references.len; i++ {
		_ = acc.add_wer(references[i], hypotheses[i], cfg)!
	}
	return acc.result(cfg.empty_ref_policy)
}

// compute_corpus_cer computes micro-averaged CER across aligned reference/hypothesis slices.
pub fn compute_corpus_cer(references []string, hypotheses []string, cfg CerConfig) !CorpusErrorRateResult {
	cfg.validate()!
	if references.len == 0 || references.len != hypotheses.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'corpus references and hypotheses must be non-empty and equal length')
	}
	mut acc := new_corpus_error_rate()
	defer {
		acc.destroy()
	}
	for i := 0; i < references.len; i++ {
		_ = acc.add_cer(references[i], hypotheses[i], cfg)!
	}
	return acc.result(cfg.empty_ref_policy)
}
