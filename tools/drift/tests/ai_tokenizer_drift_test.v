module main

import ai.tokenizer
import base.errors
import drift_v
import x.json2

fn run_ai_tokenizer_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut status := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	observed_writes := []string{}

	vocab := ['a', '!', 'x']
	defer {
		unsafe { vocab.free() }
	}
	specials := [
		tokenizer.SpecialTokenSpec{
			id:   300
			text: '<bos>'
			kind: .bos
		},
	]
	defer {
		unsafe { specials.free() }
	}

	match op {
		'tok_zero_config' {
			zc := tokenizer.TokenizerConfig{}
			if _ := zc.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tok_special_collision' {
			cfg := tokenizer.TokenizerConfig{
				vocab_version:     'v1'
				corpus_id:         'c1'
				offset_unit:       .bytes
				unknown_policy:    .byte_fallback
				max_input_bytes:   1024
				max_output_tokens: 128
			}
			bad_sp := [
				tokenizer.SpecialTokenSpec{
					id:   1
					text: '<eos>'
					kind: .eos
				},
			]
			defer {
				unsafe { bad_sp.free() }
			}
			if _ := tokenizer.new_tokenizer(cfg, vocab, bad_sp) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tok_unicode_offsets' {
			sample := 'aéïö!x'
			cfg_b := tokenizer.TokenizerConfig{
				vocab_version:     'v1'
				corpus_id:         'c1'
				offset_unit:       .bytes
				unknown_policy:    .byte_fallback
				max_input_bytes:   1024
				max_output_tokens: 128
			}
			mut tok_b := tokenizer.new_tokenizer(cfg_b, vocab, specials)!
			defer {
				tok_b.destroy()
			}
			mut om_b := tok_b.encode_with_offsets(sample)!
			defer {
				om_b.destroy()
			}
			last_b := om_b.at(om_b.len() - 1)!
			int_out = i64(last_b.end)

			cfg_cp := tokenizer.TokenizerConfig{
				vocab_version:     'v1'
				corpus_id:         'c1'
				offset_unit:       .codepoints
				unknown_policy:    .byte_fallback
				max_input_bytes:   1024
				max_output_tokens: 128
			}
			mut tok_cp := tokenizer.new_tokenizer(cfg_cp, vocab, specials)!
			defer {
				tok_cp.destroy()
			}
			mut om_cp := tok_cp.encode_with_offsets(sample)!
			defer {
				om_cp.destroy()
			}
			last_cp := om_cp.at(om_cp.len() - 1)!
			int_sec = i64(last_cp.end)

			ids := tok_b.encode(sample)!
			defer {
				unsafe { ids.free() }
			}
			dec := tok_b.decode(ids)!
			defer {
				unsafe { dec.free() }
			}
			bool_out = dec == sample
		}
		'tok_unknown_reject' {
			cfg_r := tokenizer.TokenizerConfig{
				vocab_version:     'v1'
				corpus_id:         'c1'
				offset_unit:       .bytes
				unknown_policy:    .reject
				max_input_bytes:   1024
				max_output_tokens: 128
			}
			empty_sp := []tokenizer.SpecialTokenSpec{}
			mut tok := tokenizer.new_tokenizer(cfg_r, vocab, empty_sp)!
			defer {
				tok.destroy()
			}
			if _ := tok.encode('a?x') {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tok_stream_split_utf8' {
			cfg_b := tokenizer.TokenizerConfig{
				vocab_version:     'v1'
				corpus_id:         'c1'
				offset_unit:       .bytes
				unknown_policy:    .byte_fallback
				max_input_bytes:   1024
				max_output_tokens: 128
			}
			empty_sp := []tokenizer.SpecialTokenSpec{}
			mut tok := tokenizer.new_tokenizer(cfg_b, vocab, empty_sp)!
			defer {
				tok.destroy()
			}
			ids := tok.encode('😀')!
			defer {
				unsafe { ids.free() }
			}
			mut sd := tokenizer.new_stream_decoder(16)!
			defer {
				sd.destroy()
			}
			mut dst := []u8{len: 16, cap: 16}
			defer {
				unsafe { dst.free() }
			}
			n0 := sd.push_token(&tok, ids[0], mut dst)!
			n1 := sd.push_token(&tok, ids[1], mut dst)!
			n2 := sd.push_token(&tok, ids[2], mut dst)!
			n3 := sd.push_token(&tok, ids[3], mut dst)!
			emitted := dst[..n3].bytestr()
			defer {
				unsafe { emitted.free() }
			}
			sd.finalize()!
			bool_out = n0 == 0 && n1 == 0 && n2 == 0 && emitted == '😀'
			int_out = i64(n3)
		}
		'tok_stream_truncated_finalize' {
			cfg_b := tokenizer.TokenizerConfig{
				vocab_version:     'v1'
				corpus_id:         'c1'
				offset_unit:       .bytes
				unknown_policy:    .byte_fallback
				max_input_bytes:   1024
				max_output_tokens: 128
			}
			empty_sp := []tokenizer.SpecialTokenSpec{}
			mut tok := tokenizer.new_tokenizer(cfg_b, vocab, empty_sp)!
			defer {
				tok.destroy()
			}
			ids := tok.encode('😀')!
			defer {
				unsafe { ids.free() }
			}
			mut sd := tokenizer.new_stream_decoder(16)!
			defer {
				sd.destroy()
			}
			mut dst := []u8{len: 16, cap: 16}
			defer {
				unsafe { dst.free() }
			}
			_ = sd.push_token(&tok, ids[0], mut dst)!
			if _ := sd.finalize() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'tok_decode_into_short' {
			vocab_long := ['hello']
			defer {
				unsafe { vocab_long.free() }
			}
			cfg_r := tokenizer.TokenizerConfig{
				vocab_version:     'v1'
				corpus_id:         'c1'
				offset_unit:       .bytes
				unknown_policy:    .reject
				max_input_bytes:   1024
				max_output_tokens: 128
			}
			empty_sp := []tokenizer.SpecialTokenSpec{}
			mut tok := tokenizer.new_tokenizer(cfg_r, vocab_long, empty_sp)!
			defer {
				tok.destroy()
			}
			ids := [tokenizer.TokenId(0)]
			defer {
				unsafe { ids.free() }
			}
			mut dst := [u8(0x31), 0x32]
			defer {
				unsafe { dst.free() }
			}
			if _ := tok.decode_into(ids, mut dst) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = dst[0] == 0x31 && dst[1] == 0x32
		}
		'tok_invalid_utf8' {
			cfg_b := tokenizer.TokenizerConfig{
				vocab_version:     'v1'
				corpus_id:         'c1'
				offset_unit:       .bytes
				unknown_policy:    .byte_fallback
				max_input_bytes:   1024
				max_output_tokens: 128
			}
			empty_sp := []tokenizer.SpecialTokenSpec{}
			mut tok := tokenizer.new_tokenizer(cfg_b, vocab, empty_sp)!
			defer {
				tok.destroy()
			}
			bad_bytes := [u8(0xff), 0xfe]
			defer {
				unsafe { bad_bytes.free() }
			}
			bad_str := bad_bytes.bytestr()
			defer {
				unsafe { bad_str.free() }
			}
			if _ := tok.encode(bad_str) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['status'] = json2.Any(status)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if status != '' {
				status.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload_json := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload_json, observed_writes)
	}
}

fn test_ai_tokenizer_contract() ! {
	cases := [
		'zero-config-fails-closed',
		'special-token-collision-rejected',
		'unicode-roundtrip-and-byte-vs-codepoint-offsets',
		'unknown-token-reject-policy-fails-closed',
		'stream-decoder-buffers-split-utf8-across-tokens',
		'stream-decoder-finalize-rejects-truncated-utf8',
		'decode-into-short-buffer-preserves-dst',
		'invalid-utf8-input-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-tokenizer'
		test:     'tools.drift.tests.ai_tokenizer_drift_test#test_ai_tokenizer_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_tokenizer_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
