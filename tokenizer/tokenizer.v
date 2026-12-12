// Module tokenizer implements model-compatible Unicode tokenization,
// collision-checked special tokens, explicit byte/codepoint offset maps, and
// streaming partial-UTF-8 detokenization.
module tokenizer

import ai
import base.errors
import codec.text
import inspect

// Local stable error codes for module ai.tokenizer (150200..150299).
pub const err_invalid_config = 150201
pub const err_uninitialized = 150202
pub const err_invalid_utf8 = 150203
pub const err_token_collision = 150204
pub const err_unknown_token = 150205
pub const err_invalid_token_id = 150206
pub const err_limit_exceeded = 150207
pub const err_buffer_too_small = 150208
pub const err_out_of_bounds = 150209
pub const err_incomplete_utf8 = 150210
pub const err_not_implemented = 150299

// TokenId is a model vocabulary token identifier.
pub type TokenId = u32

// OffsetUnit declares whether TokenSpan start/end offsets count UTF-8 bytes or Unicode codepoints.
// Zero value .unset fails closed.
pub enum OffsetUnit {
	unset
	bytes
	codepoints
}

// UnknownTokenPolicy defines how encode handles text not matched by the base vocabulary.
// Zero value .unset fails closed.
pub enum UnknownTokenPolicy {
	unset
	reject
	map_to_unk
	byte_fallback
}

// SpecialTokenKind categorizes reserved control/special vocabulary tokens.
// Zero value .unset fails closed.
pub enum SpecialTokenKind {
	unset
	bos
	eos
	pad
	unk
	sep
	control
}

// SpecialTokenSpec declares a reserved special token with its explicit ID and text.
pub struct SpecialTokenSpec {
pub:
	id   TokenId
	text string
	kind SpecialTokenKind
}

// TokenSpan pairs a TokenId with its half-open [start, end) offset in explicit OffsetUnit.
pub struct TokenSpan {
pub:
	id    TokenId
	start int
	end   int
	unit  OffsetUnit
}

// OffsetMap owns the sequence of TokenSpan offsets produced by encode_with_offsets.
pub struct OffsetMap {
mut:
	initialized bool
	unit_kind   OffsetUnit
	spans       []TokenSpan
}

// TokenizerConfig configures vocabulary versioning, offset units, unknown handling, and ceilings.
pub struct TokenizerConfig {
pub:
	vocab_version          string
	corpus_id              string
	offset_unit            OffsetUnit
	unknown_policy         UnknownTokenPolicy
	max_input_bytes        int
	max_output_tokens      int
	allow_special_in_input bool
}

// Tokenizer encodes UTF-8 text into TokenIds and decodes TokenIds back to UTF-8.
pub struct Tokenizer {
mut:
	initialized bool
	cfg         TokenizerConfig
	digest      inspect.Digest
	vocab       []string
	specials    []SpecialTokenSpec
	byte_base   TokenId
	unk_id      TokenId
	has_unk     bool
}

// StreamDecoder incrementally decodes TokenIds into complete UTF-8 chunks,
// buffering incomplete multi-byte UTF-8 sequences across token boundaries.
pub struct StreamDecoder {
mut:
	initialized bool
	pending     []u8
	max_pending int
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn matches_at(haystack string, pos int, needle string) bool {
	if needle == '' || pos + needle.len > haystack.len {
		return false
	}
	for i := 0; i < needle.len; i++ {
		if haystack[pos + i] != needle[i] {
			return false
		}
	}
	return true
}

fn utf8_char_len(b u8) int {
	if b < 0x80 {
		return 1
	}
	if (b & 0xe0) == 0xc0 {
		return 2
	}
	if (b & 0xf0) == 0xe0 {
		return 3
	}
	return 4
}

fn count_codepoints_in_slice(s string, start int, len int) int {
	mut count := 0
	for i := 0; i < len; i++ {
		if (s[start + i] & 0xc0) != 0x80 {
			count++
		}
	}
	return count
}

fn append_u32_be(mut buf []u8, val u32) {
	buf << u8((val >> 24) & 0xff)
	buf << u8((val >> 16) & 0xff)
	buf << u8((val >> 8) & 0xff)
	buf << u8(val & 0xff)
}

fn append_str_len_prefixed(mut buf []u8, s string) {
	append_u32_be(mut buf, u32(s.len))
	for i := 0; i < s.len; i++ {
		buf << s[i]
	}
}

fn compute_vocab_digest(cfg TokenizerConfig, vocab []string, specials []SpecialTokenSpec) inspect.Digest {
	mut total := 32 + cfg.vocab_version.len + cfg.corpus_id.len
	for v in vocab {
		total += 4 + v.len
	}
	for sp in specials {
		total += 12 + sp.text.len
	}
	mut buf := []u8{cap: total}
	append_str_len_prefixed(mut buf, cfg.vocab_version)
	append_str_len_prefixed(mut buf, cfg.corpus_id)
	append_u32_be(mut buf, u32(cfg.offset_unit))
	append_u32_be(mut buf, u32(cfg.unknown_policy))
	append_u32_be(mut buf, u32(vocab.len))
	for v in vocab {
		append_str_len_prefixed(mut buf, v)
	}
	append_u32_be(mut buf, u32(specials.len))
	for sp in specials {
		append_u32_be(mut buf, sp.id)
		append_u32_be(mut buf, u32(sp.kind))
		append_str_len_prefixed(mut buf, sp.text)
	}
	d := ai.digest_bytes(buf)
	if buf.cap > 0 {
		unsafe { buf.free() }
	}
	return d
}

fn (t &Tokenizer) resolve_token_text(id TokenId) !(string, u8, bool) {
	if !t.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tokenizer is not initialized')
	}
	if u64(id) < u64(t.vocab.len) {
		return t.vocab[int(id)], 0, false
	}
	if t.cfg.unknown_policy == .byte_fallback && u64(id) >= u64(t.byte_base)
		&& u64(id) < u64(t.byte_base) + u64(256) {
		return '', u8(u64(id) - u64(t.byte_base)), true
	}
	for sp in t.specials {
		if sp.id == id {
			return sp.text, 0, false
		}
	}
	return errors.new_literal(err_invalid_token_id, .invalid_input, 'invalid token id')
}

// validate verifies that SpecialTokenSpec has a non-empty text and valid kind.
pub fn (s SpecialTokenSpec) validate() ! {
	if s.text == '' || s.kind == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'special token requires non-empty text and valid kind')
	}
	text.view(s.text) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'special token text is invalid utf-8')
	}
}

// validate verifies TokenizerConfig policies and positive bounds.
pub fn (c TokenizerConfig) validate() ! {
	if !ai.is_safe_id(c.vocab_version) || !ai.is_safe_id(c.corpus_id)
		|| c.offset_unit == .unset || c.unknown_policy == .unset
		|| c.max_input_bytes <= 0 || c.max_output_tokens <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid tokenizer config')
	}
}

// is_valid reports whether OffsetMap is initialized.
pub fn (m &OffsetMap) is_valid() bool {
	return m.initialized
}

// len returns the number of token spans in OffsetMap.
pub fn (m &OffsetMap) len() int {
	return m.spans.len
}

// unit returns the OffsetUnit declared for all spans in OffsetMap.
pub fn (m &OffsetMap) unit() OffsetUnit {
	return m.unit_kind
}

// at returns the TokenSpan at index, or err_out_of_bounds.
pub fn (m &OffsetMap) at(index int) !TokenSpan {
	if !m.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'offset map is not initialized')
	}
	if index < 0 || index >= m.spans.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'offset map index out of bounds')
	}
	return m.spans[index]
}

// destroy releases OffsetMap storage idempotently under -gc none.
pub fn (mut m OffsetMap) destroy() {
	if !m.initialized {
		return
	}
	m.initialized = false
	if m.spans.cap > 0 {
		unsafe { m.spans.free() }
	}
	m.spans = []TokenSpan{}
}

// new_tokenizer constructs a collision-checked Tokenizer from base vocab and special tokens.
pub fn new_tokenizer(cfg TokenizerConfig, vocab []string, specials []SpecialTokenSpec) !Tokenizer {
	cfg.validate()!
	if vocab.len == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'vocab must not be empty')
	}
	for i := 0; i < vocab.len; i++ {
		v := vocab[i]
		if v == '' {
			return errors.new_literal(err_invalid_config, .invalid_input, 'vocab entry must not be empty')
		}
		text.view(v) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_utf8, .invalid_input, 'vocab entry is invalid utf-8')
		}
		for j := 0; j < i; j++ {
			if vocab[j] == v {
				return errors.new_literal(err_token_collision, .conflict, 'duplicate vocab entry')
			}
		}
	}
	byte_base := TokenId(vocab.len)
	reserved_end := if cfg.unknown_policy == .byte_fallback {
		byte_base + TokenId(256)
	} else {
		byte_base
	}
	mut has_unk := false
	mut unk_id := TokenId(0)
	for i := 0; i < specials.len; i++ {
		sp := specials[i]
		sp.validate()!
		if sp.id < reserved_end {
			return errors.new_literal(err_token_collision, .conflict, 'special token id collides with base or byte-fallback vocab')
		}
		for v in vocab {
			if sp.text == v {
				return errors.new_literal(err_token_collision, .conflict, 'special token text collides with vocab entry')
			}
		}
		for j := 0; j < i; j++ {
			if specials[j].id == sp.id || specials[j].text == sp.text {
				return errors.new_literal(err_token_collision, .conflict, 'duplicate special token id or text')
			}
		}
		if sp.kind == .unk {
			has_unk = true
			unk_id = sp.id
		}
	}
	if cfg.unknown_policy == .map_to_unk && !has_unk {
		return errors.new_literal(err_invalid_config, .invalid_input, 'map_to_unk requires an unk special token')
	}

	mut vocab_copy := []string{len: vocab.len, cap: vocab.len}
	for i := 0; i < vocab.len; i++ {
		vocab_copy[i] = clone_str_owned(vocab[i])
	}
	mut specials_copy := []SpecialTokenSpec{len: specials.len, cap: specials.len}
	for i := 0; i < specials.len; i++ {
		specials_copy[i] = SpecialTokenSpec{
			id:   specials[i].id
			text: clone_str_owned(specials[i].text)
			kind: specials[i].kind
		}
	}
	cfg_copy := TokenizerConfig{
		vocab_version:          clone_str_owned(cfg.vocab_version)
		corpus_id:              clone_str_owned(cfg.corpus_id)
		offset_unit:            cfg.offset_unit
		unknown_policy:         cfg.unknown_policy
		max_input_bytes:        cfg.max_input_bytes
		max_output_tokens:      cfg.max_output_tokens
		allow_special_in_input: cfg.allow_special_in_input
	}
	digest := compute_vocab_digest(cfg_copy, vocab_copy, specials_copy)
	return Tokenizer{
		initialized: true
		cfg:         cfg_copy
		digest:      digest
		vocab:       vocab_copy
		specials:    specials_copy
		byte_base:   byte_base
		unk_id:      unk_id
		has_unk:     has_unk
	}
}

// is_valid reports whether Tokenizer is initialized.
pub fn (t &Tokenizer) is_valid() bool {
	return t.initialized
}

// vocab_size returns total assignable vocabulary slots (base + byte fallback + specials).
pub fn (t &Tokenizer) vocab_size() int {
	if !t.initialized {
		return 0
	}
	if t.cfg.unknown_policy == .byte_fallback {
		return t.vocab.len + 256 + t.specials.len
	}
	return t.vocab.len + t.specials.len
}

// vocab_digest returns the SHA-256 digest pinning vocabulary and special-token definitions.
pub fn (t &Tokenizer) vocab_digest() inspect.Digest {
	return t.digest
}

// special_token_id looks up the TokenId for a registered SpecialTokenKind.
pub fn (t &Tokenizer) special_token_id(kind SpecialTokenKind) ?TokenId {
	if !t.initialized || kind == .unset {
		return none
	}
	for sp in t.specials {
		if sp.kind == kind {
			return sp.id
		}
	}
	return none
}

// token_bytes_into writes the raw byte representation of token id into dst without mutating dst on error.
pub fn (t &Tokenizer) token_bytes_into(id TokenId, mut dst []u8) !int {
	s, byte_val, is_byte := t.resolve_token_text(id)!
	needed := if is_byte { 1 } else { s.len }
	if dst.len < needed {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination buffer too small')
	}
	if is_byte {
		dst[0] = byte_val
		return 1
	}
	for i := 0; i < s.len; i++ {
		dst[i] = s[i]
	}
	return s.len
}

// encode tokenizes valid UTF-8 text into owned TokenIds.
pub fn (t &Tokenizer) encode(input_text string) ![]TokenId {
	mut om := t.encode_with_offsets(input_text)!
	defer {
		om.destroy()
	}
	n := om.len()
	mut ids := []TokenId{len: n, cap: n}
	for i := 0; i < n; i++ {
		ids[i] = om.spans[i].id
	}
	return ids
}

// encode_with_offsets tokenizes valid UTF-8 text and records explicit byte or codepoint spans.
pub fn (t &Tokenizer) encode_with_offsets(input_text string) !OffsetMap {
	if !t.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tokenizer is not initialized')
	}
	if input_text.len > t.cfg.max_input_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'input exceeds max_input_bytes')
	}
	text.view(input_text) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'input is invalid utf-8')
	}
	init_cap := if input_text.len < t.cfg.max_output_tokens {
		if input_text != '' { input_text.len } else { 1 }
	} else {
		t.cfg.max_output_tokens
	}
	mut spans := []TokenSpan{cap: init_cap}
	mut ok := false
	defer {
		if !ok && spans.cap > 0 {
			unsafe { spans.free() }
		}
	}
	unit := t.cfg.offset_unit
	mut bpos := 0
	mut cpos := 0
	for bpos < input_text.len {
		mut best_len := 0
		mut best_id := TokenId(0)
		if t.cfg.allow_special_in_input {
			for sp in t.specials {
				if sp.text.len > best_len && matches_at(input_text, bpos, sp.text) {
					best_len = sp.text.len
					best_id = sp.id
				}
			}
		}
		for i := 0; i < t.vocab.len; i++ {
			v := t.vocab[i]
			if v.len > best_len && matches_at(input_text, bpos, v) {
				best_len = v.len
				best_id = TokenId(i)
			}
		}
		if best_len > 0 {
			if spans.len >= t.cfg.max_output_tokens {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'output exceeds max_output_tokens')
			}
			cps := count_codepoints_in_slice(input_text, bpos, best_len)
			start_off := if unit == .bytes { bpos } else { cpos }
			end_off := if unit == .bytes { bpos + best_len } else { cpos + cps }
			spans << TokenSpan{
				id:    best_id
				start: start_off
				end:   end_off
				unit:  unit
			}
			bpos += best_len
			cpos += cps
			continue
		}
		cp_bytes := utf8_char_len(input_text[bpos])
		match t.cfg.unknown_policy {
			.reject {
				return errors.new_literal(err_unknown_token, .invalid_input, 'unknown token in input')
			}
			.map_to_unk {
				if spans.len >= t.cfg.max_output_tokens {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'output exceeds max_output_tokens')
				}
				start_off := if unit == .bytes { bpos } else { cpos }
				end_off := if unit == .bytes { bpos + cp_bytes } else { cpos + 1 }
				spans << TokenSpan{
					id:    t.unk_id
					start: start_off
					end:   end_off
					unit:  unit
				}
			}
			.byte_fallback {
				if spans.len + cp_bytes > t.cfg.max_output_tokens {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'output exceeds max_output_tokens')
				}
				for k := 0; k < cp_bytes; k++ {
					bid := t.byte_base + TokenId(input_text[bpos + k])
					start_off := if unit == .bytes { bpos + k } else { cpos }
					end_off := if unit == .bytes { bpos + k + 1 } else { cpos + 1 }
					spans << TokenSpan{
						id:    bid
						start: start_off
						end:   end_off
						unit:  unit
					}
				}
			}
			.unset {
				return errors.new_literal(err_invalid_config, .invalid_input, 'unset unknown policy')
			}
		}
		bpos += cp_bytes
		cpos += 1
	}
	ok = true
	return OffsetMap{
		initialized: true
		unit_kind:   unit
		spans:       spans
	}
}

// decode_into writes decoded UTF-8 bytes for ids into dst without partial mutation on error.
pub fn (t &Tokenizer) decode_into(ids []TokenId, mut dst []u8) !int {
	if !t.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tokenizer is not initialized')
	}
	mut total := 0
	for id in ids {
		s, _, is_byte := t.resolve_token_text(id)!
		total += if is_byte { 1 } else { s.len }
	}
	if dst.len < total {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination buffer too small')
	}
	if total == 0 {
		return 0
	}
	mut tmp := []u8{len: total, cap: total}
	defer {
		unsafe { tmp.free() }
	}
	mut pos := 0
	for id in ids {
		s, byte_val, is_byte := t.resolve_token_text(id)!
		if is_byte {
			tmp[pos] = byte_val
			pos++
		} else {
			for i := 0; i < s.len; i++ {
				tmp[pos + i] = s[i]
			}
			pos += s.len
		}
	}
	text.view_bytes(tmp) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'decoded tokens do not form valid utf-8')
	}
	for i := 0; i < total; i++ {
		dst[i] = tmp[i]
	}
	return total
}

// decode converts TokenIds into an owned valid UTF-8 string.
pub fn (t &Tokenizer) decode(ids []TokenId) !string {
	if !t.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tokenizer is not initialized')
	}
	mut total := 0
	for id in ids {
		s, _, is_byte := t.resolve_token_text(id)!
		total += if is_byte { 1 } else { s.len }
	}
	if total == 0 {
		return ''
	}
	mut buf := []u8{len: total, cap: total}
	defer {
		unsafe { buf.free() }
	}
	n := t.decode_into(ids, mut buf)!
	return buf[..n].bytestr()
}

// destroy releases Tokenizer tables idempotently under -gc none.
pub fn (mut t Tokenizer) destroy() {
	if !t.initialized {
		return
	}
	t.initialized = false
	free_str_owned(t.cfg.vocab_version)
	free_str_owned(t.cfg.corpus_id)
	if t.vocab.cap > 0 {
		unsafe { t.vocab.free() }
	}
	for sp in t.specials {
		free_str_owned(sp.text)
	}
	if t.specials.cap > 0 {
		unsafe { t.specials.free() }
	}
	t = Tokenizer{}
}

// new_stream_decoder creates a bounded streaming UTF-8 detokenizer.
pub fn new_stream_decoder(max_pending_bytes int) !StreamDecoder {
	if max_pending_bytes <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_pending_bytes must be positive')
	}
	return StreamDecoder{
		initialized: true
		pending:     []u8{cap: max_pending_bytes}
		max_pending: max_pending_bytes
	}
}

// is_valid reports whether StreamDecoder is initialized.
pub fn (d &StreamDecoder) is_valid() bool {
	return d.initialized
}

// push_token appends one token's bytes and emits any complete valid UTF-8 prefix into dst.
pub fn (mut d StreamDecoder) push_token(tok &Tokenizer, id TokenId, mut dst []u8) !int {
	if !d.initialized || !tok.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'stream decoder or tokenizer is not initialized')
	}
	s, byte_val, is_byte := tok.resolve_token_text(id)!
	tlen := if is_byte { 1 } else { s.len }
	old_len := d.pending.len
	if old_len + tlen > d.max_pending {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'stream decoder pending buffer limit exceeded')
	}
	if is_byte {
		d.pending << byte_val
	} else {
		for i := 0; i < s.len; i++ {
			d.pending << s[i]
		}
	}
	mut complete_end := 0
	mut i := 0
	plen := d.pending.len
	for i < plen {
		b0 := d.pending[i]
		if b0 < 0x80 {
			i++
			complete_end = i
			continue
		}
		if (b0 & 0xe0) == 0xc0 {
			if b0 < 0xc2 {
				d.pending.trim(old_len)
				return errors.new_literal(err_invalid_utf8, .invalid_input, 'overlong 2-byte utf-8 lead byte')
			}
			if i + 2 > plen {
				break
			}
			b1 := d.pending[i + 1]
			if (b1 & 0xc0) != 0x80 {
				d.pending.trim(old_len)
				return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid utf-8 continuation byte')
			}
			i += 2
			complete_end = i
			continue
		}
		if (b0 & 0xf0) == 0xe0 {
			if i + 1 < plen {
				b1 := d.pending[i + 1]
				if (b1 & 0xc0) != 0x80 || (b0 == 0xe0 && b1 < 0xa0) || (b0 == 0xed && b1 >= 0xa0) {
					d.pending.trim(old_len)
					return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid 3-byte utf-8 sequence')
				}
			}
			if i + 3 > plen {
				break
			}
			b2 := d.pending[i + 2]
			if (b2 & 0xc0) != 0x80 {
				d.pending.trim(old_len)
				return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid utf-8 continuation byte')
			}
			i += 3
			complete_end = i
			continue
		}
		if (b0 & 0xf8) == 0xf0 {
			if b0 > 0xf4 {
				d.pending.trim(old_len)
				return errors.new_literal(err_invalid_utf8, .invalid_input, 'utf-8 codepoint out of range')
			}
			if i + 1 < plen {
				b1 := d.pending[i + 1]
				if (b1 & 0xc0) != 0x80 || (b0 == 0xf0 && b1 < 0x90) || (b0 == 0xf4 && b1 > 0x8f) {
					d.pending.trim(old_len)
					return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid 4-byte utf-8 sequence')
				}
			}
			if i + 2 < plen && (d.pending[i + 2] & 0xc0) != 0x80 {
				d.pending.trim(old_len)
				return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid utf-8 continuation byte')
			}
			if i + 4 > plen {
				break
			}
			if (d.pending[i + 3] & 0xc0) != 0x80 {
				d.pending.trim(old_len)
				return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid utf-8 continuation byte')
			}
			i += 4
			complete_end = i
			continue
		}
		d.pending.trim(old_len)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid utf-8 lead byte')
	}
	if dst.len < complete_end {
		d.pending.trim(old_len)
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination buffer too small')
	}
	for j := 0; j < complete_end; j++ {
		dst[j] = d.pending[j]
	}
	rem := plen - complete_end
	for j := 0; j < rem; j++ {
		d.pending[j] = d.pending[complete_end + j]
	}
	d.pending.trim(rem)
	return complete_end
}

// finalize verifies no truncated UTF-8 bytes remain and resets pending state.
pub fn (mut d StreamDecoder) finalize() ! {
	if !d.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'stream decoder is not initialized')
	}
	if d.pending.len > 0 {
		d.pending.clear()
		return errors.new_literal(err_incomplete_utf8, .corrupt, 'incomplete utf-8 sequence at stream end')
	}
}

// reset clears buffered partial bytes without freeing capacity.
pub fn (mut d StreamDecoder) reset() {
	d.pending.clear()
}

// destroy releases StreamDecoder buffer storage idempotently under -gc none.
pub fn (mut d StreamDecoder) destroy() {
	if !d.initialized {
		return
	}
	d.initialized = false
	if d.pending.cap > 0 {
		unsafe { d.pending.free() }
	}
	d.pending = []u8{}
}
