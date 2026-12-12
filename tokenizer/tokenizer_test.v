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
