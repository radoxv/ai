module structured

import base.errors
import base.validate
import codec.json
import codec.schema

fn make_test_limits() GrammarLimits {
	return GrammarLimits{
		max_states:       64
		max_output_bytes: 128
		max_depth:        8
		max_fields:       2
		max_choices:      4
	}
}

fn test_limits_and_boundary_flag() ! {
	assert !syntactic_validity_implies_semantic_truth()

	zero_l := GrammarLimits{}
	if _ := zero_l.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_choice_grammar_mask_advance_and_finalize() ! {
	choices := ['yes', 'no', 'maybe']
	defer {
		unsafe { (&array(&choices)).free() }
	}
	mut g := compile_choices(choices, make_test_limits())!
	defer {
		g.destroy()
		g.destroy()
	}
	assert g.is_valid()
	assert g.digest().is_valid()

	mut dec := new_constrained_decoder(&g)!
	defer {
		dec.destroy()
		dec.destroy()
	}
	assert dec.is_valid()
	assert !dec.is_complete()

	cands := ['y', 'n', 'x']
	defer {
		unsafe { (&array(&cands)).free() }
	}
	mut mask := [false, false, false]
	defer {
		unsafe { mask.free() }
	}
	n := dec.allowed_next_mask_into(cands, mut mask)!
	assert n == 2
	assert mask[0] && mask[1] && !mask[2]

	// Reject invalid chunk without mutating buffer.
	if _ := dec.advance('z') {
		assert false
	} else {
		assert errors.code_of(err) == err_grammar_violation
		errors.destroy_error(err)
	}

	dec.advance('ye')!
	assert !dec.is_complete()
	if _ := dec.finalize() {
		assert false
	} else {
		assert errors.code_of(err) == err_incomplete_output
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	dec.advance('s')!
	assert dec.is_complete()
	dec.finalize()!
}

fn test_schema_compilation_and_json_decoder() ! {
	fields_ok := [
		schema.FieldSpec{
			id:          1
			name:        'name'
			kind:        .string_t
			requirement: .required
		},
		schema.FieldSpec{
			id:          2
			name:        'count'
			kind:        .i64_t
			requirement: .required
		},
	]
	defer {
		unsafe { (&array(&fields_ok)).free() }
	}
	slim := schema.SchemaLimits{
		max_fields:     8
		max_name_bytes: 32
	}
	mut s_ok := schema.new_schema('Item', schema.SchemaVersion{ major: 1 }, fields_ok, slim)!
	defer {
		s_ok.destroy()
	}
	mut g := compile_schema(&s_ok, make_test_limits())!
	defer {
		g.destroy()
	}
	assert g.is_valid()
	assert g.digest().is_valid()

	mut dec := new_constrained_decoder(&g)!
	defer {
		dec.destroy()
	}
	dec.advance('{"name":"a","count":1}')!
	assert dec.is_complete()
	dec.finalize()!

	// Schema exceeding max_fields rejected.
	fields_3 := [
		schema.FieldSpec{
			id:          1
			name:        'a'
			kind:        .i64_t
			requirement: .required
		},
		schema.FieldSpec{
			id:          2
			name:        'b'
			kind:        .i64_t
			requirement: .required
		},
		schema.FieldSpec{
			id:          3
			name:        'c'
			kind:        .i64_t
			requirement: .required
		},
	]
	defer {
		unsafe { (&array(&fields_3)).free() }
	}
	mut s_3 := schema.new_schema('TooMany', schema.SchemaVersion{ major: 1 }, fields_3, slim)!
	defer {
		s_3.destroy()
	}
	if _ := compile_schema(&s_3, make_test_limits()) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
}

fn sem_check_positive_count(doc &json.JsonDocument, mut report validate.Report, user_data voidptr) ! {
	_ = user_data
	root := doc.root()!
	fv := root.get('count') or { return error('missing count') }
	val := fv.as_i64()!
	if val <= 0 {
		report.add('count', 1, 'count must be positive')!
	}
}

fn test_validate_structured_json_separates_syntax_and_semantics() ! {
	fields := [
		schema.FieldSpec{
			id:          1
			name:        'count'
			kind:        .i64_t
			requirement: .required
		},
	]
	defer {
		unsafe { (&array(&fields)).free() }
	}
	mut s := schema.new_schema('Counter', schema.SchemaVersion{ major: 1 }, fields, schema.SchemaLimits{
		max_fields:     4
		max_name_bytes: 32
	})!
	defer {
		s.destroy()
	}
	jlim := json.JsonLimits{
		max_bytes:        1024
		max_depth:        8
		max_members:      32
		max_string_bytes: 256
		max_tokens:       64
	}

	// Syntactically valid, semantically invalid.
	raw_sem_fail := '{"count":0}'.bytes()
	defer {
		unsafe { raw_sem_fail.free() }
	}
	mut rep1 := validate_structured_json(raw_sem_fail, &s, .reject, jlim, 8, sem_check_positive_count,
		unsafe { nil })!
	defer {
		rep1.destroy()
		rep1.destroy()
	}
	assert rep1.is_syntactically_valid()
	assert !rep1.is_semantically_valid()
	assert !rep1.is_fully_valid()
	assert rep1.structural_count() == 0
	assert rep1.semantic_count() == 1

	// Malformed JSON -> structural violation.
	raw_bad := '{bad'.bytes()
	defer {
		unsafe { raw_bad.free() }
	}
	mut rep2 := validate_structured_json(raw_bad, &s, .reject, jlim, 8, sem_check_positive_count,
		unsafe { nil })!
	defer {
		rep2.destroy()
	}
	assert !rep2.is_syntactically_valid()
	assert !rep2.is_semantically_valid()
	assert rep2.structural_count() == 1
	assert rep2.semantic_count() == 0

	// Schema mismatch (valid JSON, wrong field type) -> structural violation >= 1.
	raw_schema_bad := '{"count":"not-an-int"}'.bytes()
	defer {
		unsafe { raw_schema_bad.free() }
	}
	mut rep3 := validate_structured_json(raw_schema_bad, &s, .reject, jlim, 8, sem_check_positive_count,
		unsafe { nil })!
	defer {
		rep3.destroy()
	}
	assert !rep3.is_syntactically_valid()
	assert rep3.structural_count() >= 1
}

fn test_json_constrained_decoder_rejects_garbage_and_schema_violations() ! {
	fields := [
		schema.FieldSpec{
			id:          1
			name:        'name'
			kind:        .string_t
			requirement: .required
		},
		schema.FieldSpec{
			id:          2
			name:        'count'
			kind:        .i64_t
			requirement: .required
		},
	]
	defer {
		unsafe { (&array(&fields)).free() }
	}
	mut s := schema.new_schema('Item', schema.SchemaVersion{ major: 1 }, fields, schema.SchemaLimits{
		max_fields:     4
		max_name_bytes: 32
	})!
	defer {
		s.destroy()
	}
	lim := GrammarLimits{
		max_states:       64
		max_output_bytes: 128
		max_depth:        2
		max_fields:       2
		max_choices:      4
	}
	mut g := compile_schema(&s, lim)!
	defer {
		g.destroy()
	}

	// 1. Garbage text rejected
	mut d_garbage := new_constrained_decoder(&g)!
	defer {
		d_garbage.destroy()
	}
	if _ := d_garbage.advance('{]]:, nope {{}} [ 1e}') {
		assert false
	} else {
		assert errors.code_of(err) == err_grammar_violation
		errors.destroy_error(err)
	}
	assert !d_garbage.is_complete()

	// 2. Empty {} missing required field rejected
	mut d_empty := new_constrained_decoder(&g)!
	defer {
		d_empty.destroy()
	}
	if _ := d_empty.advance('{}') {
		assert false
	} else {
		assert errors.code_of(err) == err_grammar_violation
		errors.destroy_error(err)
	}
	if _ := d_empty.finalize() {
		assert false
	} else {
		assert errors.code_of(err) == err_incomplete_output
		errors.destroy_error(err)
	}

	// 3. Unknown key rejected
	mut d_unk := new_constrained_decoder(&g)!
	defer {
		d_unk.destroy()
	}
	if _ := d_unk.advance('{"name":"a","count":1,"extra":2}') {
		assert false
	} else {
		assert errors.code_of(err) == err_grammar_violation
		errors.destroy_error(err)
	}

	// 4. Wrong value type rejected
	mut d_type := new_constrained_decoder(&g)!
	defer {
		d_type.destroy()
	}
	if _ := d_type.advance('{"name":"a","count":"bad"}') {
		assert false
	} else {
		assert errors.code_of(err) == err_grammar_violation
		errors.destroy_error(err)
	}

	// 5. Depth > max_depth (max_depth = 2) rejected
	mut d_depth := new_constrained_decoder(&g)!
	defer {
		d_depth.destroy()
	}
	if _ := d_depth.advance('{"name":{"a":{"b":1}}}') {
		assert false
	} else {
		assert errors.code_of(err) == err_grammar_violation
		errors.destroy_error(err)
	}
}
