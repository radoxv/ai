module skills

import base.errors
import codec.schema
import security.capabilities

fn make_skill_schema() !schema.Schema {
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

fn test_boundary_flags_and_zero_config() {
	assert !has_direct_resource_access()
	assert requires_external_approval()

	if _ := (CatalogConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	if _ := new_catalog(CatalogConfig{ max_skills: 0 }) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_requirement_and_spec_validation() ! {
	mut sc := make_skill_schema()!
	defer {
		sc.destroy()
	}

	// Unset requirement kind
	if _ := (Requirement{ name: 'r1' }).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_spec
		errors.destroy_error(err)
	}

	// Zero or invalid capability right
	if _ := (Requirement{
		kind:           .capability_right
		name:           'read'
		required_right: 0
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_spec
		errors.destroy_error(err)
	}

	if _ := (Requirement{
		kind:           .capability_right
		name:           'bad_bits'
		required_right: u32(1) << 20
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_spec
		errors.destroy_error(err)
	}

	// Unset max_data_class
	if _ := (Requirement{
		kind:           .max_data_class
		name:           'dc'
		max_data_class: .unset
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_spec
		errors.destroy_error(err)
	}

	// Nil schema rejected
	if _ := (SkillSpec{
		name:        's1'
		version:     '1.0.0'
		description: 'desc'
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_spec
		errors.destroy_error(err)
	}

	// Unsafe tool name rejected
	bad_tools := ['bad tool']
	defer {
		unsafe { (&array(&bad_tools)).free() }
	}
	if _ := (SkillSpec{
		name:         's1'
		version:      '1.0.0'
		description:  'desc'
		input_schema: &sc
		tool_names:   bad_tools
	}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_spec
		errors.destroy_error(err)
	}
}

fn test_catalog_register_describe_duplicate_and_capacity() ! {
	mut sc := make_skill_schema()!
	defer {
		sc.destroy()
	}

	mut cat := new_catalog(CatalogConfig{ max_skills: 2 })!
	defer {
		cat.destroy()
	}
	assert cat.is_valid()
	assert cat.len() == 0

	reqs := [
		Requirement{
			kind:           .capability_right
			name:           'read_fs'
			required_right: capabilities.right_read
		},
	]
	tools := ['search_docs']
	defer {
		unsafe {
			(&array(&reqs)).free()
			(&array(&tools)).free()
		}
	}

	spec := SkillSpec{
		name:                    'doc-qa'
		version:                 '1.0.0'
		description:             'Answer questions over docs'
		input_schema:            &sc
		requirements:            reqs
		tool_names:              tools
		requires_human_approval: false
	}
	cat.register(spec)!
	assert cat.len() == 1

	// Duplicate rejected atomically without changing len
	if _ := cat.register(spec) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_skill
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert cat.len() == 1

	view := cat.describe('doc-qa')!
	assert view.name == 'doc-qa'
	assert view.version == '1.0.0'
	assert view.requirement_count == 1
	assert view.tool_count == 1
	assert !view.requires_human_approval

	if _ := cat.describe('missing-skill') {
		assert false
	} else {
		assert errors.code_of(err) == err_not_found
		assert errors.category_of(err) == .not_found
		errors.destroy_error(err)
	}

	// Fill capacity then reject 3rd
	spec2 := SkillSpec{
		name:         'summarize'
		version:      '1.0.0'
		description:  'Summarize text'
		input_schema: &sc
	}
	cat.register(spec2)!
	assert cat.len() == 2

	spec3 := SkillSpec{
		name:         'translate'
		version:      '1.0.0'
		description:  'Translate text'
		input_schema: &sc
	}
	if _ := cat.register(spec3) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
}

fn test_compatibility_evaluation_and_missing_reports() ! {
	mut sc := make_skill_schema()!
	defer {
		sc.destroy()
	}

	mut cat := new_catalog(CatalogConfig{ max_skills: 4 })!
	defer {
		cat.destroy()
	}

	reqs := [
		Requirement{
			kind:           .capability_right
			name:           'write_fs'
			required_right: capabilities.right_write
		},
		Requirement{
			kind: .tool_registered
			name: 'fs_write'
		},
		Requirement{
			kind:           .max_data_class
			name:           'data_ceiling'
			max_data_class: .internal
		},
		Requirement{
			kind: .offline_only
			name: 'airgap'
		},
		Requirement{
			kind: .approval_required
			name: 'ops_signoff'
		},
	]
	tools := ['fs_write', 'audit_emit']
	defer {
		unsafe {
			(&array(&reqs)).free()
			(&array(&tools)).free()
		}
	}

	cat.register(SkillSpec{
		name:                    'guarded-edit'
		version:                 '1.0.0'
		description:             'Guarded file edit'
		input_schema:            &sc
		requirements:            reqs
		tool_names:              tools
		requires_human_approval: true
	})!

	reg_tools := ['fs_write', 'audit_emit']
	defer {
		unsafe { (&array(&reg_tools)).free() }
	}

	// All preconditions satisfied
	mut ok_rep := cat.check_compatibility('guarded-edit', capabilities.right_write | capabilities.right_read,
		reg_tools, .internal, true, true)!
	defer {
		ok_rep.destroy()
	}
	assert ok_rep.is_valid()
	assert ok_rep.is_compatible()
	assert ok_rep.requires_external_approval
	assert ok_rep.missing_count() == 0
	if _ := ok_rep.missing_at(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}

	// Missing right + missing approval + offline_only violated + excessive data_class + missing tool
	partial_tools := ['fs_write']
	defer {
		unsafe { (&array(&partial_tools)).free() }
	}
	mut bad_rep := cat.check_compatibility('guarded-edit', capabilities.right_read,
		partial_tools, .restricted_pii, false, false)!
	defer {
		bad_rep.destroy()
	}
	assert bad_rep.is_valid()
	assert !bad_rep.is_compatible()
	assert bad_rep.missing_count() == 5
	assert bad_rep.denial_reason != ''
	first_missing := bad_rep.missing_at(0)!
	assert first_missing.starts_with('missing_right:')
}
