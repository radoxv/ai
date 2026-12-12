module main

import ai.skills
import base.errors
import codec.schema
import drift_v
import security.capabilities
import x.json2

fn make_drift_skill_schema() !schema.Schema {
	fields := [
		schema.FieldSpec{
			id:          1
			name:        'query'
			kind:        .string_t
			requirement: .required
			max_bytes:   256
		},
	]
	defer {
		unsafe { (&array(&fields)).free() }
	}
	return schema.new_schema('skill_in', schema.SchemaVersion{ major: 1, minor: 0 }, fields,
		schema.SchemaLimits{
			max_fields:     8
			max_name_bytes: 64
		})
}

fn run_ai_skills_case(mut ctx drift_v.DriftContext, case_id string) ! {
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

	match op {
		'skills_zero_config' {
			if _ := skills.new_catalog(skills.CatalogConfig{}) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'skills_boundary_flags' {
			bool_out = skills.has_direct_resource_access()
			bool_sec = skills.requires_external_approval()
		}
		'skills_duplicate_rejected' {
			mut sc := make_drift_skill_schema()!
			defer {
				sc.destroy()
			}
			mut cat := skills.new_catalog(skills.CatalogConfig{ max_skills: 4 })!
			defer {
				cat.destroy()
			}
			spec := skills.SkillSpec{
				name:         'doc-qa'
				version:      '1.0.0'
				description:  'Doc QA'
				input_schema: &sc
			}
			cat.register(spec)!
			if _ := cat.register(spec) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(cat.len())
		}
		'skills_compat_pass' {
			mut sc := make_drift_skill_schema()!
			defer {
				sc.destroy()
			}
			mut cat := skills.new_catalog(skills.CatalogConfig{ max_skills: 4 })!
			defer {
				cat.destroy()
			}
			reqs := [
				skills.Requirement{
					kind:           .capability_right
					name:           'read_fs'
					required_right: capabilities.right_read
				},
				skills.Requirement{
					kind: .approval_required
					name: 'ops'
				},
			]
			tools := ['search_docs']
			defer {
				unsafe {
					(&array(&reqs)).free()
					(&array(&tools)).free()
				}
			}
			cat.register(skills.SkillSpec{
				name:                    'doc-qa'
				version:                 '1.0.0'
				description:             'Doc QA'
				input_schema:            &sc
				requirements:            reqs
				tool_names:              tools
				requires_human_approval: true
			})!
			mut rep := cat.check_compatibility('doc-qa', capabilities.right_read, tools,
				.internal, true, true)!
			defer {
				rep.destroy()
			}
			bool_out = rep.is_compatible()
			int_out = i64(rep.missing_count())
		}
		'skills_compat_missing' {
			mut sc := make_drift_skill_schema()!
			defer {
				sc.destroy()
			}
			mut cat := skills.new_catalog(skills.CatalogConfig{ max_skills: 4 })!
			defer {
				cat.destroy()
			}
			reqs := [
				skills.Requirement{
					kind:           .capability_right
					name:           'write_fs'
					required_right: capabilities.right_write
				},
				skills.Requirement{
					kind: .approval_required
					name: 'ops'
				},
			]
			defer {
				unsafe { (&array(&reqs)).free() }
			}
			cat.register(skills.SkillSpec{
				name:                    'guarded-edit'
				version:                 '1.0.0'
				description:             'Guarded edit'
				input_schema:            &sc
				requirements:            reqs
				requires_human_approval: true
			})!
			empty_tools := []string{}
			mut rep := cat.check_compatibility('guarded-edit', capabilities.right_read,
				empty_tools, .internal, true, false)!
			defer {
				rep.destroy()
			}
			bool_out = rep.is_compatible()
			int_out = i64(rep.missing_count())
		}
		'skills_data_class_denied' {
			mut sc := make_drift_skill_schema()!
			defer {
				sc.destroy()
			}
			mut cat := skills.new_catalog(skills.CatalogConfig{ max_skills: 4 })!
			defer {
				cat.destroy()
			}
			reqs := [
				skills.Requirement{
					kind:           .max_data_class
					name:           'ceiling'
					max_data_class: .internal
				},
			]
			defer {
				unsafe { (&array(&reqs)).free() }
			}
			cat.register(skills.SkillSpec{
				name:         'pub-only'
				version:      '1.0.0'
				description:  'Public/internal only'
				input_schema: &sc
				requirements: reqs
			})!
			empty_tools := []string{}
			mut rep := cat.check_compatibility('pub-only', capabilities.right_read,
				empty_tools, .restricted_pii, true, true)!
			defer {
				rep.destroy()
			}
			bool_out = rep.is_compatible()
			int_out = i64(rep.missing_count())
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
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ai_skills_contract() ! {
	cases := [
		'zero-config-fails-closed',
		'boundary-flags-declarative-external-approval',
		'duplicate-skill-rejected-atomically',
		'all-preconditions-met-reports-compatible',
		'missing-right-and-approval-reported-explicitly',
		'excessive-data-class-denies-compatibility',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-skills'
		test:     'tools.drift.tests.ai_skills_drift_test#test_ai_skills_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_skills_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
