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

struct TrieNode {
mut:
	first_byte  u8
	has_token   bool
	token_id    TokenId
	edge_off    int
	edge_len    int
	first_child int
	child_count int
}

struct TrieEntry {
	text string
	id   TokenId
}

// Tokenizer encodes UTF-8 text into TokenIds and decodes TokenIds back to UTF-8.
pub struct Tokenizer {
mut:
	initialized bool
	cfg         TokenizerConfig
	digest      inspect.Digest
	vocab       []string
	specials    []SpecialTokenSpec
	trie_nodes  []TrieNode
	trie_edges  []u8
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

fn fnv1a_64_str(s string) u64 {
	mut h := u64(14695981039346656037)
	for i := 0; i < s.len; i++ {
		h ^= u64(s[i])
		h *= u64(1099511628211)
	}
	return h
}

fn hash_u32(v u32) u64 {
	mut h := u64(v) ^ u64(0x9e3779b97f4a7c15)
	h ^= h >> 30
	h *= u64(0xbf58476d1ce4e5b9)
	h ^= h >> 27
	h *= u64(0x94d049bb133111eb)
	return h ^ (h >> 31)
}

fn hash_table_cap(n int) !int {
	if n < 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'negative table size')
	}
	max_items := 1 << 28
	if n > max_items {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'vocabulary cardinality exceeds limit')
	}
	mut cap := 4
	need := u64(n) * 2
	for u64(cap) < need {
		cap <<= 1
	}
	return cap
}

fn str_less_bytes(a string, b string) bool {
	min_len := if a.len < b.len { a.len } else { b.len }
	for i := 0; i < min_len; i++ {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return a.len < b.len
}

fn sort_trie_entries(mut entries []TrieEntry) {
	n := entries.len
	if n <= 1 {
		return
	}
	cutoff := 16
	mut lo := 0
	for lo < n {
		rem := n - lo
		hi := if rem > cutoff { lo + cutoff } else { n }
		for i := lo + 1; i < hi; i++ {
			key := entries[i]
			mut j := i - 1
			for j >= lo && str_less_bytes(key.text, entries[j].text) {
				entries[j + 1] = entries[j]
				j--
			}
			entries[j + 1] = key
		}
		lo = hi
	}
	if n <= cutoff {
		return
	}
	mut tmp := []TrieEntry{len: n, cap: n}
	unsafe { tmp.flags.set(.noslices) }
	defer {
		unsafe { tmp.free() }
	}
	mut width := cutoff
	mut src_primary := true
	for width < n {
		mut left := 0
		for left < n {
			rem := n - left
			mid := if rem > width { left + width } else { n }
			right := if rem > width && rem - width > width { mid + width } else { n }
			mut a := left
			mut b := mid
			mut out := left
			if src_primary {
				for a < mid && b < right {
					if str_less_bytes(entries[b].text, entries[a].text) {
						tmp[out] = entries[b]
						b++
					} else {
						tmp[out] = entries[a]
						a++
					}
					out++
				}
				for a < mid {
					tmp[out] = entries[a]
					a++
					out++
				}
				for b < right {
					tmp[out] = entries[b]
					b++
					out++
				}
			} else {
				for a < mid && b < right {
					if str_less_bytes(tmp[b].text, tmp[a].text) {
						entries[out] = tmp[b]
						b++
					} else {
						entries[out] = tmp[a]
						a++
					}
					out++
				}
				for a < mid {
					entries[out] = tmp[a]
					a++
					out++
				}
				for b < right {
					entries[out] = tmp[b]
					b++
					out++
				}
			}
			left = right
		}
		src_primary = !src_primary
		if width > max_int / 2 {
			break
		}
		width <<= 1
	}
	if !src_primary {
		for i := 0; i < n; i++ {
			entries[i] = tmp[i]
		}
	}
}

// build_compact_trie builds a BFS-contiguous, path-compressed flat radix trie
// over all unique non-empty vocabulary (and optional special) token strings.
fn build_compact_trie(vocab []string, specials []SpecialTokenSpec, include_specials bool) !([]TrieNode, []u8) {
	spec_count := if include_specials { specials.len } else { 0 }
	if vocab.len > max_int - spec_count {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'trie entry count overflow')
	}
	k_count := vocab.len + spec_count
	if k_count > (max_int - 1) / 2 {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'trie node count overflow')
	}
	mut total_edge_bytes := 0
	for v in vocab {
		if v.len > max_int - total_edge_bytes {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'trie edge byte size overflow')
		}
		total_edge_bytes += v.len
	}
	if include_specials {
		for sp in specials {
			if sp.text.len > max_int - total_edge_bytes {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'trie edge byte size overflow')
			}
			total_edge_bytes += sp.text.len
		}
	}
	mut entries := []TrieEntry{len: k_count, cap: k_count}
	unsafe { entries.flags.set(.noslices) }
	defer {
		unsafe { entries.free() }
	}
	for i := 0; i < vocab.len; i++ {
		entries[i] = TrieEntry{
			text: vocab[i]
			id:   TokenId(i)
		}
	}
	if include_specials {
		for i := 0; i < specials.len; i++ {
			entries[vocab.len + i] = TrieEntry{
				text: specials[i].text
				id:   specials[i].id
			}
		}
	}
	sort_trie_entries(mut entries)

	max_nodes := k_count * 2 + 1
	edge_cap := if total_edge_bytes > 0 { total_edge_bytes } else { 1 }
	mut nodes := []TrieNode{cap: max_nodes}
	mut edges := []u8{cap: edge_cap}
	mut q_node := []int{cap: max_nodes}
	mut q_lo := []int{cap: max_nodes}
	mut q_hi := []int{cap: max_nodes}
	mut q_depth := []int{cap: max_nodes}
	unsafe {
		nodes.flags.set(.noslices)
		edges.flags.set(.noslices)
		q_node.flags.set(.noslices)
		q_lo.flags.set(.noslices)
		q_hi.flags.set(.noslices)
		q_depth.flags.set(.noslices)
	}
	defer {
		unsafe {
			q_node.free()
			q_lo.free()
			q_hi.free()
			q_depth.free()
		}
	}
	nodes << TrieNode{}
	q_node << 0
	q_lo << 0
	q_hi << k_count
	q_depth << 0
	mut q_head := 0
	for q_head < q_node.len {
		u := q_node[q_head]
		mut lo := q_lo[q_head]
		hi := q_hi[q_head]
		depth := q_depth[q_head]
		q_head++
		if lo < hi && entries[lo].text.len == depth {
			nodes[u].has_token = true
			nodes[u].token_id = entries[lo].id
			lo++
		}
		if lo >= hi {
			continue
		}
		nodes[u].first_child = nodes.len
		mut child_cnt := 0
		mut p := lo
		for p < hi {
			fb := entries[p].text[depth]
			g_lo := p
			p++
			for p < hi && entries[p].text[depth] == fb {
				p++
			}
			g_hi := p
			first_s := entries[g_lo].text
			last_s := entries[g_hi - 1].text
			rem_a := first_s.len - depth
			rem_b := last_s.len - depth
			min_rem := if rem_a < rem_b { rem_a } else { rem_b }
			mut lcp := 1
			for lcp < min_rem && first_s[depth + lcp] == last_s[depth + lcp] {
				lcp++
			}
			edge_off := edges.len
			for k := 0; k < lcp; k++ {
				edges << first_s[depth + k]
			}
			child_idx := nodes.len
			nodes << TrieNode{
				first_byte: fb
				edge_off:   edge_off
				edge_len:   lcp
			}
			q_node << child_idx
			q_lo << g_lo
			q_hi << g_hi
			q_depth << depth + lcp
			child_cnt++
		}
		nodes[u].child_count = child_cnt
	}
	return nodes, edges
}

fn (t &Tokenizer) trie_longest_match(input_text string, bpos int) (int, TokenId) {
	if t.trie_nodes.len == 0 {
		return 0, TokenId(0)
	}
	mut u := 0
	mut pos := bpos
	mut best_len := 0
	mut best_id := TokenId(0)
	in_len := input_text.len
	for pos < in_len {
		fc := t.trie_nodes[u].first_child
		cc := t.trie_nodes[u].child_count
		if cc == 0 {
			break
		}
		target := input_text[pos]
		mut found_idx := -1
		if cc <= 8 {
			end_c := fc + cc
			for c := fc; c < end_c; c++ {
				fb := t.trie_nodes[c].first_byte
				if fb == target {
					found_idx = c
					break
				}
				if fb > target {
					break
				}
			}
		} else {
			mut lo := fc
			mut hi := fc + cc - 1
			for lo <= hi {
				mid := lo + ((hi - lo) >> 1)
				fb := t.trie_nodes[mid].first_byte
				if fb == target {
					found_idx = mid
					break
				}
				if fb < target {
					lo = mid + 1
				} else {
					hi = mid - 1
				}
			}
		}
		if found_idx < 0 {
			break
		}
		child := t.trie_nodes[found_idx]
		elen := child.edge_len
		if pos + elen > in_len {
			break
		}
		mut matched := true
		eoff := child.edge_off
		for k := 1; k < elen; k++ {
			if t.trie_edges[eoff + k] != input_text[pos + k] {
				matched = false
				break
			}
		}
		if !matched {
			break
		}
		pos += elen
		u = found_idx
		if child.has_token {
			best_len = pos - bpos
			best_id = child.token_id
		}
	}
	return best_len, best_id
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
	if u64(vocab.len) + u64(256) > u64(max_u32) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'vocab exceeds TokenId address space')
	}
	v_cap := hash_table_cap(vocab.len)!
	v_mask := u64(v_cap - 1)
	mut vocab_slots := []int{len: v_cap, cap: v_cap}
	unsafe { vocab_slots.flags.set(.noslices) }
	defer {
		unsafe { vocab_slots.free() }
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
		mut pos := int(fnv1a_64_str(v) & v_mask)
		for {
			cur := vocab_slots[pos]
			if cur == 0 {
				vocab_slots[pos] = i + 1
				break
			}
			if vocab[cur - 1] == v {
				return errors.new_literal(err_token_collision, .conflict, 'duplicate vocab entry')
			}
			pos = int(u64(pos + 1) & v_mask)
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
	if specials.len > 0 {
		s_cap := hash_table_cap(specials.len)!
		s_mask := u64(s_cap - 1)
		mut spec_text_slots := []int{len: s_cap, cap: s_cap}
		mut spec_id_slots := []int{len: s_cap, cap: s_cap}
		unsafe {
			spec_text_slots.flags.set(.noslices)
			spec_id_slots.flags.set(.noslices)
		}
		defer {
			unsafe {
				spec_text_slots.free()
				spec_id_slots.free()
			}
		}
		for i := 0; i < specials.len; i++ {
			sp := specials[i]
			sp.validate()!
			if sp.id < reserved_end {
				return errors.new_literal(err_token_collision, .conflict, 'special token id collides with base or byte-fallback vocab')
			}
			mut vpos := int(fnv1a_64_str(sp.text) & v_mask)
			for {
				cur := vocab_slots[vpos]
				if cur == 0 {
					break
				}
				if vocab[cur - 1] == sp.text {
					return errors.new_literal(err_token_collision, .conflict, 'special token text collides with vocab entry')
				}
				vpos = int(u64(vpos + 1) & v_mask)
			}
			mut ipos := int(hash_u32(u32(sp.id)) & s_mask)
			for {
				cur := spec_id_slots[ipos]
				if cur == 0 {
					spec_id_slots[ipos] = i + 1
					break
				}
				if specials[cur - 1].id == sp.id {
					return errors.new_literal(err_token_collision, .conflict, 'duplicate special token id or text')
				}
				ipos = int(u64(ipos + 1) & s_mask)
			}
			mut tpos := int(fnv1a_64_str(sp.text) & s_mask)
			for {
				cur := spec_text_slots[tpos]
				if cur == 0 {
					spec_text_slots[tpos] = i + 1
					break
				}
				if specials[cur - 1].text == sp.text {
					return errors.new_literal(err_token_collision, .conflict, 'duplicate special token id or text')
				}
				tpos = int(u64(tpos + 1) & s_mask)
			}
			if sp.kind == .unk {
				has_unk = true
				unk_id = sp.id
			}
		}
	}
	if cfg.unknown_policy == .map_to_unk && !has_unk {
		return errors.new_literal(err_invalid_config, .invalid_input, 'map_to_unk requires an unk special token')
	}

	mut trie_nodes, mut trie_edges := build_compact_trie(vocab, specials, cfg.allow_special_in_input)!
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
		trie_nodes:  trie_nodes
		trie_edges:  trie_edges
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
		best_len, best_id := t.trie_longest_match(input_text, bpos)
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

const max_decoded_bytes = max_int - 64

fn checked_add_decoded_bytes(total int, piece int) !int {
	if total < 0 || piece < 0 || piece > max_decoded_bytes - total {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'decoded byte length overflow')
	}
	return total + piece
}

fn (t &Tokenizer) decoded_size_and_validity(ids []TokenId) !(int, bool) {
	mut total := 0
	mut pending := [4]u8{}
	mut used := 0
	mut width := 0
	mut valid := true
	for id in ids {
		s, b, is_byte := t.resolve_token_text(id)!
		total = checked_add_decoded_bytes(total, if is_byte { 1 } else { s.len })!
		if !valid {
			continue
		}
		if !is_byte {
			// Vocabulary and special-token strings are already valid standalone UTF-8.
			valid = used == 0 || s.len == 0
			continue
		}
		if used == 0 {
			width = utf8_char_len(b)
			if width == 1 {
				continue
			}
		}
		pending[used] = b
		used++
		if used == width {
			raw := unsafe { (&pending[0]).vbytes(width) }
			text.view_bytes(raw) or {
				errors.destroy_error(err)
				valid = false
			}
			used = 0
		}
	}
	return total, valid && used == 0
}

fn token_ids_overlap_output(ids []TokenId, dst []u8, written int) bool {
	src := uint(ids.data)
	out := uint(dst.data)
	return if src < out {
		out - src < uint(ids.len) * sizeof(TokenId)
	} else {
		src - out < uint(written)
	}
}

// decode_into writes decoded UTF-8 bytes for ids into dst without partial mutation on error.
pub fn (t &Tokenizer) decode_into(ids []TokenId, mut dst []u8) !int {
	if !t.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tokenizer is not initialized')
	}
	total, valid_utf8 := t.decoded_size_and_validity(ids)!
	if dst.len < total {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination buffer too small')
	}
	if !valid_utf8 {
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'decoded tokens do not form valid utf-8')
	}
	if total > 0 && token_ids_overlap_output(ids, dst, total) {
		// vlint:allow(mem-into-direct-alloc): Variable-width output can overwrite unread aliased token IDs.
		mut tmp := []u8{len: total, cap: total}
		defer {
			unsafe { tmp.free() }
		}
		t.write_decoded_tokens(ids, mut tmp)!
		for i in 0 .. total {
			dst[i] = tmp[i]
		}
	} else {
		t.write_decoded_tokens(ids, mut dst)!
	}
	return total
}

fn (t &Tokenizer) write_decoded_tokens(ids []TokenId, mut dst []u8) ! {
	mut pos := 0
	for id in ids {
		s, byte_val, is_byte := t.resolve_token_text(id)!
		if is_byte {
			dst[pos] = byte_val
			pos++
		} else {
			for i := 0; i < s.len; i++ {
				dst[pos + i] = s[i]
			}
			pos += s.len
		}
	}
}

// decode converts TokenIds into an owned valid UTF-8 string.
pub fn (t &Tokenizer) decode(ids []TokenId) !string {
	if !t.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tokenizer is not initialized')
	}
	mut total := 0
	for id in ids {
		s, _, is_byte := t.resolve_token_text(id)!
		piece := if is_byte { 1 } else { s.len }
		total = checked_add_decoded_bytes(total, piece)!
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
	if t.trie_nodes.cap > 0 {
		unsafe { t.trie_nodes.free() }
	}
	if t.trie_edges.cap > 0 {
		unsafe { t.trie_edges.free() }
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
	if !d.initialized || tok == unsafe { nil } || !tok.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'stream decoder or tokenizer is not initialized')
	}
	s, byte_val, is_byte := tok.resolve_token_text(id)!
	tlen := if is_byte { 1 } else { s.len }
	old_len := d.pending.len
	if tlen > d.max_pending - old_len {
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
