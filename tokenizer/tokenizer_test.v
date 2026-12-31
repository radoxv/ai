module tokenizer

import base.errors

fn make_byte_fallback_cfg(unit OffsetUnit) TokenizerConfig {
	return TokenizerConfig{
		vocab_version:          'v1'
		corpus_id:              'test-corpus'
		offset_unit:            unit
		unknown_policy:         .byte_fallback
		max_input_bytes:        4096
		max_output_tokens:      1024
		allow_special_in_input: true
	}
}

fn test_zero_config_and_special_collisions() {
	zero_cfg := TokenizerConfig{}
	if _ := zero_cfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	vocab := ['a', 'b']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	// Special ID colliding with base vocab [0..2) or byte fallback [2..258).
	bad_specials := [
		SpecialTokenSpec{
			id:   1
			text: '<eos>'
			kind: .eos
		},
	]
	defer {
		unsafe { bad_specials.free() }
	}
	cfg := make_byte_fallback_cfg(.bytes)
	if _ := new_tokenizer(cfg, vocab, bad_specials) {
		assert false
	} else {
		assert errors.code_of(err) == err_token_collision
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Special text colliding with vocab text.
	bad_text_specials := [
		SpecialTokenSpec{
			id:   300
			text: 'a'
			kind: .control
		},
	]
	defer {
		unsafe { bad_text_specials.free() }
	}
	if _ := new_tokenizer(cfg, vocab, bad_text_specials) {
		assert false
	} else {
		assert errors.code_of(err) == err_token_collision
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
}

fn test_unicode_roundtrip_and_byte_vs_codepoint_offsets() {
	vocab := ['a', '!', 'x']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	specials := [
		SpecialTokenSpec{
			id:   300
			text: '<bos>'
			kind: .bos
		},
	]
	defer {
		unsafe { specials.free() }
	}

	// 'aéïö!x' -> 1 + 2 + 2 + 2 + 1 + 1 = 9 bytes, 6 codepoints.
	sample := 'aéïö!x'

	mut tok_bytes := new_tokenizer(make_byte_fallback_cfg(.bytes), vocab, specials) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		tok_bytes.destroy()
	}
	assert tok_bytes.is_valid()
	assert tok_bytes.vocab_digest().is_valid()
	assert tok_bytes.vocab_size() == 3 + 256 + 1

	mut om_bytes := tok_bytes.encode_with_offsets(sample) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		om_bytes.destroy()
	}
	assert om_bytes.unit() == .bytes
	last_b := om_bytes.at(om_bytes.len() - 1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert last_b.end == 9

	ids := tok_bytes.encode(sample) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		unsafe { ids.free() }
	}
	decoded := tok_bytes.decode(ids) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		unsafe { decoded.free() }
	}
	assert decoded == sample

	mut tok_cp := new_tokenizer(make_byte_fallback_cfg(.codepoints), vocab, specials) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		tok_cp.destroy()
	}
	mut om_cp := tok_cp.encode_with_offsets(sample) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		om_cp.destroy()
	}
	assert om_cp.unit() == .codepoints
	last_cp := om_cp.at(om_cp.len() - 1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert last_cp.end == 6
}

fn test_unknown_reject_invalid_utf8_and_decode_into_atomicity() {
	vocab := ['hello', 'world']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	specials := []SpecialTokenSpec{}
	cfg_reject := TokenizerConfig{
		vocab_version:     'v1'
		corpus_id:         'c1'
		offset_unit:       .bytes
		unknown_policy:    .reject
		max_input_bytes:   1024
		max_output_tokens: 128
	}
	mut tok := new_tokenizer(cfg_reject, vocab, specials) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		tok.destroy()
	}

	if _ := tok.encode('hello?') {
		assert false
	} else {
		assert errors.code_of(err) == err_unknown_token
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Invalid UTF-8 input.
	bad_utf8_bytes := [u8(0xff), 0xfe]
	defer {
		unsafe { bad_utf8_bytes.free() }
	}
	bad_utf8 := bad_utf8_bytes.bytestr()
	defer {
		unsafe { bad_utf8.free() }
	}
	if _ := tok.encode(bad_utf8) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_utf8
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// decode_into short buffer preserves dst.
	ids := [TokenId(0)]
	defer {
		unsafe { ids.free() }
	}
	mut short_dst := [u8(0x41), 0x42]
	defer {
		unsafe { short_dst.free() }
	}
	if _ := tok.decode_into(ids, mut short_dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_buffer_too_small
		errors.destroy_error(err)
	}
	assert short_dst[0] == 0x41 && short_dst[1] == 0x42
}

fn test_stream_decoder_split_utf8_and_truncated_finalize() {
	vocab := ['ok']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	specials := []SpecialTokenSpec{}
	mut tok := new_tokenizer(make_byte_fallback_cfg(.bytes), vocab, specials) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		tok.destroy()
	}

	// U+1F600 '😀' is 0xF0 0x9F 0x98 0x80.
	emoji_ids := tok.encode('😀') or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		unsafe { emoji_ids.free() }
	}
	assert emoji_ids.len == 4
	mut decoded := [u8(0x41), 0x42, 0x43, 0x44, 0x45]
	defer {
		unsafe { decoded.free() }
	}
	// Two valid fallback bytes followed by a vocabulary token would truncate the code point.
	bad_ids := [emoji_ids[0], emoji_ids[1], TokenId(0)]
	defer {
		unsafe { bad_ids.free() }
	}
	if _ := tok.decode_into(bad_ids, mut decoded) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_utf8
		errors.destroy_error(err)
	}
	assert decoded[0] == 0x41 && decoded[1] == 0x42 && decoded[2] == 0x43
	assert decoded[3] == 0x44 && decoded[4] == 0x45
	n := tok.decode_into(emoji_ids, mut decoded) or { panic(err) }
	assert n == 4 && decoded[0] == 0xf0 && decoded[1] == 0x9f
	assert decoded[2] == 0x98 && decoded[3] == 0x80 && decoded[4] == 0x45

	mut sd := new_stream_decoder(16) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		sd.destroy()
	}
	mut dst := []u8{len: 16, cap: 16}
	defer {
		unsafe { dst.free() }
	}
	n0 := sd.push_token(&tok, emoji_ids[0], mut dst) or {
		errors.destroy_error(err)
		assert false
		return
	}
	n1 := sd.push_token(&tok, emoji_ids[1], mut dst) or {
		errors.destroy_error(err)
		assert false
		return
	}
	n2 := sd.push_token(&tok, emoji_ids[2], mut dst) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert n0 == 0 && n1 == 0 && n2 == 0
	n3 := sd.push_token(&tok, emoji_ids[3], mut dst) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert n3 == 4
	emitted := dst[..n3].bytestr()
	defer {
		unsafe { emitted.free() }
	}
	assert emitted == '😀'
	sd.finalize() or {
		errors.destroy_error(err)
		assert false
	}

	// Truncated finalize fails with err_incomplete_utf8 (.corrupt).
	_ = sd.push_token(&tok, emoji_ids[0], mut dst) or {
		errors.destroy_error(err)
		assert false
		return
	}
	if _ := sd.finalize() {
		assert false
	} else {
		assert errors.code_of(err) == err_incomplete_utf8
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}

	mut aliased_dst := unsafe { (&u8(emoji_ids.data) + sizeof(TokenId)).vbytes(4) }
	n_alias := tok.decode_into(emoji_ids, mut aliased_dst) or { panic(err) }
	assert n_alias == 4 && aliased_dst == decoded[..4]
}

fn test_high_valued_token_id_no_negative_narrowing() {
	vocab := ['a', 'b']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	high_id := TokenId(0x8000_0001)
	unknown_high_id := TokenId(0x8000_0002)
	specials := [
		SpecialTokenSpec{
			id:   high_id
			text: '<high>'
			kind: .control
		},
	]
	defer {
		unsafe { (&array(&specials)).free() }
	}
	mut tok := new_tokenizer(make_byte_fallback_cfg(.bytes), vocab, specials) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		tok.destroy()
	}

	ok_ids := [high_id]
	defer {
		unsafe { ok_ids.free() }
	}
	decoded := tok.decode(ok_ids) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		unsafe { decoded.free() }
	}
	assert decoded == '<high>'

	bad_ids := [unknown_high_id]
	defer {
		unsafe { bad_ids.free() }
	}
	if _ := tok.decode(bad_ids) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_token_id
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn oracle_matches_at(hay string, pos int, needle string) bool {
	if needle == '' || pos + needle.len > hay.len {
		return false
	}
	for i := 0; i < needle.len; i++ {
		if hay[pos + i] != needle[i] {
			return false
		}
	}
	return true
}

// Independent O(|input| * |vocab|) linear-scan oracle matching HEAD d916b7a.
fn oracle_encode_linear(cfg TokenizerConfig, vocab []string, specials []SpecialTokenSpec, input_text string) ![]TokenSpan {
	byte_base := TokenId(vocab.len)
	mut unk_id := TokenId(0)
	for sp in specials {
		if sp.kind == .unk {
			unk_id = sp.id
		}
	}
	mut spans := []TokenSpan{cap: if input_text != '' { input_text.len } else { 1 }}
	unsafe { spans.flags.set(.noslices) }
	mut bpos := 0
	mut cpos := 0
	for bpos < input_text.len {
		mut best_len := 0
		mut best_id := TokenId(0)
		if cfg.allow_special_in_input {
			for sp in specials {
				if sp.text.len > best_len && oracle_matches_at(input_text, bpos, sp.text) {
					best_len = sp.text.len
					best_id = sp.id
				}
			}
		}
		for i := 0; i < vocab.len; i++ {
			v := vocab[i]
			if v.len > best_len && oracle_matches_at(input_text, bpos, v) {
				best_len = v.len
				best_id = TokenId(i)
			}
		}
		if best_len > 0 {
			if spans.len >= cfg.max_output_tokens {
				unsafe { spans.free() }
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_output_tokens')
			}
			cps := count_codepoints_in_slice(input_text, bpos, best_len)
			s_off := if cfg.offset_unit == .bytes { bpos } else { cpos }
			e_off := if cfg.offset_unit == .bytes { bpos + best_len } else { cpos + cps }
			spans << TokenSpan{
				id:    best_id
				start: s_off
				end:   e_off
				unit:  cfg.offset_unit
			}
			bpos += best_len
			cpos += cps
			continue
		}
		cp_bytes := utf8_char_len(input_text[bpos])
		match cfg.unknown_policy {
			.reject {
				unsafe { spans.free() }
				return errors.new_literal(err_unknown_token, .invalid_input, 'unknown')
			}
			.map_to_unk {
				if spans.len >= cfg.max_output_tokens {
					unsafe { spans.free() }
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_output_tokens')
				}
				s_off := if cfg.offset_unit == .bytes { bpos } else { cpos }
				e_off := if cfg.offset_unit == .bytes { bpos + cp_bytes } else { cpos + 1 }
				spans << TokenSpan{
					id:    unk_id
					start: s_off
					end:   e_off
					unit:  cfg.offset_unit
				}
			}
			.byte_fallback {
				if spans.len + cp_bytes > cfg.max_output_tokens {
					unsafe { spans.free() }
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_output_tokens')
				}
				for k := 0; k < cp_bytes; k++ {
					s_off := if cfg.offset_unit == .bytes { bpos + k } else { cpos }
					e_off := if cfg.offset_unit == .bytes { bpos + k + 1 } else { cpos + 1 }
					spans << TokenSpan{
						id:    byte_base + TokenId(input_text[bpos + k])
						start: s_off
						end:   e_off
						unit:  cfg.offset_unit
					}
				}
			}
			.unset {
				unsafe { spans.free() }
				return errors.new_literal(err_invalid_config, .invalid_input, 'unset')
			}
		}
		bpos += cp_bytes
		cpos += 1
	}
	return spans
}

fn make_tok_label(idx int) string {
	mut digits := [20]u8{}
	mut dlen := 0
	mut v := idx
	if v == 0 {
		digits[0] = `0`
		dlen = 1
	} else {
		for v > 0 {
			digits[dlen] = u8(`0` + (v % 10))
			v /= 10
			dlen++
		}
	}
	prefix := 'tok_'
	total := prefix.len + dlen
	mut raw := unsafe { malloc_noscan(total + 1) }
	for i := 0; i < prefix.len; i++ {
		unsafe {
			raw[i] = prefix[i]
		}
	}
	for i := 0; i < dlen; i++ {
		unsafe {
			raw[prefix.len + i] = digits[dlen - 1 - i]
		}
	}
	unsafe {
		raw[total] = 0
		return raw.vstring_with_len(total)
	}
}

fn test_ad25_compact_trie_differential_oracle_specials_and_precedence() ! {
	// Overlapping prefixes, short special vs long vocab, short vocab vs long special, UTF-8 & emoji.
	vocab := ['a', 'ab', 'abc', 'abcd', 'abx', '<', '<e', '<eos>!', 'café', 'é', '🚀', ' ']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	specials := [
		SpecialTokenSpec{
			id:   500
			text: '<eos>'
			kind: .eos
		},
		SpecialTokenSpec{
			id:   501
			text: '!'
			kind: .control
		},
		SpecialTokenSpec{
			id:   502
			text: '<unk>'
			kind: .unk
		},
	]
	defer {
		unsafe { specials.free() }
	}
	inputs := [
		'',
		'a ab abc abcd abce abx',
		'<eos> <eos>! <e < !',
		'café é 🚀 😀🎉 <unk> xyz',
		'<<<<eos><eos>!abcdabx!🚀',
	]
	defer {
		unsafe { (&array(&inputs)).free() }
	}
	units := [OffsetUnit.bytes, OffsetUnit.codepoints]
	defer {
		unsafe { units.free() }
	}
	policies := [UnknownTokenPolicy.byte_fallback, UnknownTokenPolicy.map_to_unk]
	defer {
		unsafe { policies.free() }
	}
	allow_flags := [true, false]
	defer {
		unsafe { allow_flags.free() }
	}
	for unit in units {
		for pol in policies {
			for allow_sp in allow_flags {
				cfg := TokenizerConfig{
					vocab_version:          'v1'
					corpus_id:              'oracle'
					offset_unit:            unit
					unknown_policy:         pol
					max_input_bytes:        4096
					max_output_tokens:      1024
					allow_special_in_input: allow_sp
				}
				mut tok := new_tokenizer(cfg, vocab, specials)!
				for inp in inputs {
					mut om := tok.encode_with_offsets(inp)!
					exp := oracle_encode_linear(cfg, vocab, specials, inp)!
					assert om.len() == exp.len
					for idx := 0; idx < exp.len; idx++ {
						got_sp := om.at(idx)!
						assert got_sp == exp[idx]
					}
					om.destroy()
					unsafe { exp.free() }
				}
				tok.destroy()
				tok.destroy()
			}
		}
	}

	// Multibyte byte_fallback hitting exact max_output_tokens ceiling (4-byte emoji needs 4 tokens).
	tight_cfg := TokenizerConfig{
		vocab_version:     'v1'
		corpus_id:         'tight'
		offset_unit:       .codepoints
		unknown_policy:    .byte_fallback
		max_input_bytes:   64
		max_output_tokens: 3
	}
	mut tok_tight := new_tokenizer(tight_cfg, vocab, specials)!
	defer {
		tok_tight.destroy()
	}
	if _ := tok_tight.encode_with_offsets('😀') {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	// Constructor error precedence parity:
	// [a, a, ''] -> err_token_collision (at index 1 before empty at index 2).
	// [a, '', a] -> err_invalid_config (at index 1 before dup at index 2).
	base_cfg := make_byte_fallback_cfg(.bytes)
	dup_then_empty := ['a', 'a', '']
	defer {
		unsafe { (&array(&dup_then_empty)).free() }
	}
	if mut t_bad1 := new_tokenizer(base_cfg, dup_then_empty, []SpecialTokenSpec{}) {
		t_bad1.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_token_collision
		errors.destroy_error(err)
	}
	empty_then_dup := ['a', '', 'a']
	defer {
		unsafe { (&array(&empty_then_dup)).free() }
	}
	if mut t_bad2 := new_tokenizer(base_cfg, empty_then_dup, []SpecialTokenSpec{}) {
		t_bad2.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// Large 4096-entry vocabulary build, encode, and idempotent destroy under -gc none LSan.
	n_large := 4096
	mut large_vocab := []string{len: n_large, cap: n_large}
	unsafe { large_vocab.flags.set(.noslices) }
	defer {
		for s in large_vocab {
			unsafe { s.free() }
		}
		unsafe { (&array(&large_vocab)).free() }
	}
	for i := 0; i < n_large; i++ {
		large_vocab[i] = make_tok_label(i)
	}
	mut tok_large := new_tokenizer(base_cfg, large_vocab, []SpecialTokenSpec{})!
	defer {
		tok_large.destroy()
		tok_large.destroy()
	}
	large_ids := tok_large.encode('tok_0tok_4095tok_1234')!
	defer {
		unsafe { large_ids.free() }
	}
	assert large_ids.len == 3
	assert large_ids[0] == TokenId(0)
	assert large_ids[1] == TokenId(4095)
	assert large_ids[2] == TokenId(1234)
}

fn test_stream_decoder_nil_tokenizer_fails_closed() ! {
	mut sd := new_stream_decoder(16)!
	defer {
		sd.destroy()
	}
	mut dst := []u8{len: 16, cap: 16}
	defer {
		unsafe { dst.free() }
	}
	nil_tok := unsafe { &Tokenizer(nil) }
	if _ := sd.push_token(nil_tok, TokenId(0), mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Safe decoded-byte ceiling rejects totals exceeding max_decoded_bytes (leaving headroom for NUL + array overhead).
	assert checked_add_decoded_bytes(max_decoded_bytes - 10, 10)! == max_decoded_bytes
	if _ := checked_add_decoded_bytes(max_decoded_bytes, 1) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
}
