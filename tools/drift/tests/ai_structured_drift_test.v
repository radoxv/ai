module main

import ai.structured
import base.errors
import base.validate
import codec.json
import codec.schema
import drift_v
import x.json2

fn sem_positive(doc &json.JsonDocument, mut report validate.Report, user_data voidptr) ! {
	_ = user_data
	root := doc.root()!
	fv := root.get('count') or { return error('missing count') }
	v := fv.as_i64()!
	if v <= 0 {
		report.add('count', 1, 'count must be positive')!
	}
}

fn run_ai_structured_case(mut ctx drift_v.DriftContext, case_id string) ! {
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

	glim := structured.GrammarLimits{
		max_states:       64
		max_output_bytes: 128
		max_depth:        8
		max_fields:       2
		max_choices:      4
	}

	match op {
		'struct_zero_limits' {
			l := structured.GrammarLimits{}
			if _ := l.validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'struct_boundary_flag' {
			bool_out = structured.syntactic_validity_implies_semantic_truth()
		}
		'struct_choice_decoder' {
			choices := ['yes', 'no']
			defer {
				unsafe { (&array(&choices)).free() }
			}
			mut g := structured.compile_choices(choices, glim)!
			defer {
				g.destroy()
			}
			mut dec := structured.new_constrained_decoder(&g)!
			defer {
				dec.destroy()
			}
			cands := ['y', 'x']
			defer {
				unsafe { (&array(&cands)).free() }
			}
			mut mask := [false, false]
			defer {
				unsafe { mask.free() }
			}
			int_out = dec.allowed_next_mask_into(cands, mut mask)!
			dec.advance('yes')!
			dec.finalize()!
			bool_out = dec.is_complete()
		}
		'struct_choice_incomplete' {
			choices := ['yes', 'no']
			defer {
				unsafe { (&array(&choices)).free() }
			}
			mut g := structured.compile_choices(choices, glim)!
			defer {
				g.destroy()
			}
			mut dec := structured.new_constrained_decoder(&g)!
			defer {
				dec.destroy()
			}
			dec.advance('ye')!
			if _ := dec.finalize() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'struct_schema_limit' {
			fields := [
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
				unsafe { (&array(&fields)).free() }
			}
			mut s := schema.new_schema('TooMany', schema.SchemaVersion{ major: 1 }, fields,
				schema.SchemaLimits{
					max_fields:     8
					max_name_bytes: 32
				})!
			defer {
				s.destroy()
			}
			if _ := structured.compile_schema(&s, glim) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'struct_syntax_ok_semantic_fail' {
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
			mut s := schema.new_schema('Counter', schema.SchemaVersion{ major: 1 }, fields,
				schema.SchemaLimits{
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
			raw := '{"count":0}'.bytes()
			defer {
				unsafe { raw.free() }
			}
			mut rep := structured.validate_structured_json(raw, &s, .reject, jlim, 8,
				sem_positive, unsafe { nil })!
			defer {
				rep.destroy()
			}
			bool_out = rep.is_syntactically_valid()
			bool_sec = rep.is_semantically_valid()
			int_out = rep.structural_count()
			int_sec = rep.semantic_count()
		}
		'struct_malformed_json' {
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
			mut s := schema.new_schema('Counter', schema.SchemaVersion{ major: 1 }, fields,
				schema.SchemaLimits{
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
			raw := '{bad'.bytes()
			defer {
				unsafe { raw.free() }
			}
			mut rep := structured.validate_structured_json(raw, &s, .reject, jlim, 8,
				sem_positive, unsafe { nil })!
			defer {
				rep.destroy()
			}
			bool_out = rep.is_syntactically_valid()
			int_out = rep.structural_count()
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
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ai_structured_contract() ! {
	cases := [
		'zero-limits-fail-closed',
		'syntactic-validity-never-implies-semantic-truth',
		'choice-grammar-masks-and-finalizes-valid-choice',
		'incomplete-choice-fails-finalize',
		'schema-exceeding-field-limit-rejected',
		'valid-json-violating-semantic-rule-separates-reports',
		'malformed-json-records-structural-violation',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-structured'
		test:     'tools.drift.tests.ai_structured_drift_test#test_ai_structured_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_structured_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
