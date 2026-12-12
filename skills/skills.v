// Module skills provides a declarative catalog of AI skill specifications,
// verifiable capability/tool/data-class preconditions, and compatibility
// reporting with zero direct OS or physical resource access.
module skills

import ai
import base.errors
import codec.schema
import security.capabilities

// Local stable error codes for module ai.skills (151600..151699).
pub const err_invalid_config = 151601
pub const err_uninitialized = 151602
pub const err_invalid_spec = 151603
pub const err_duplicate_skill = 151604
pub const err_not_found = 151605
pub const err_limit_exceeded = 151606
pub const err_out_of_bounds = 151607
pub const err_not_implemented = 151699

// RequirementKind classifies one declarative precondition required to invoke a skill.
// Zero value .unset fails closed.
pub enum RequirementKind {
	unset
	capability_right
	tool_registered
	max_data_class
	offline_only
	approval_required
}

// Requirement declares one verifiable precondition on rights, tools, data class, or approval.
pub struct Requirement {
pub:
	kind           RequirementKind
	name           string
	required_right u32
	max_data_class ai.DataClass
}

// SkillSpec declares a skill's identity, input schema, required tools, and preconditions.
pub struct SkillSpec {
pub:
	name                    string
	version                 string
	description             string
	input_schema            &schema.Schema = unsafe { nil }
	requirements            []Requirement
	tool_names              []string
	requires_human_approval bool
}

// SkillSpecView is a borrowed read-only summary returned by SkillCatalog.describe.
pub struct SkillSpecView {
pub:
	name                    string
	version                 string
	description             string
	requirement_count       int
	tool_count              int
	requires_human_approval bool
}

// SkillReport summarizes declarative compatibility evaluation and explicit missing preconditions.
pub struct SkillReport {
pub:
	skill_name                 string
	compatible                 bool
	denial_reason              string
	requires_external_approval bool
mut:
	initialized          bool
	missing_requirements []string
}

// CatalogConfig configures maximum skill capacity for SkillCatalog.
pub struct CatalogConfig {
pub:
	max_skills int
}

// SkillCatalog stores declarative SkillSpecs and evaluates preconditions without side effects.
pub struct SkillCatalog {
mut:
	initialized bool
	max_skills  int
	specs       []SkillSpec
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn make_missing_entry(prefix string, name string) string {
	return '${prefix}${name}'
}

// has_direct_resource_access reports false: ai.skills is purely declarative.
pub fn has_direct_resource_access() bool {
	return false
}

// requires_external_approval reports true: skill activation requires external authorization.
pub fn requires_external_approval() bool {
	return true
}

// validate verifies Requirement kind and kind-specific parameters.
pub fn (r Requirement) validate() ! {
	if r.kind == .unset || !ai.is_safe_id(r.name) {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'requirement kind and name must be valid')
	}
	match r.kind {
		.capability_right {
			if r.required_right == 0 || (r.required_right & ~capabilities.right_all_valid) != 0 {
				return errors.new_literal(err_invalid_spec, .invalid_input, 'invalid capability right in requirement')
			}
		}
		.tool_registered {}
		.max_data_class {
			if r.max_data_class == .unset {
				return errors.new_literal(err_invalid_spec, .invalid_input, 'max_data_class requirement must not be unset')
			}
		}
		.offline_only {}
		.approval_required {}
		.unset {
			return errors.new_literal(err_invalid_spec, .invalid_input, 'requirement kind must not be unset')
		}
	}
}

// validate verifies SkillSpec identifiers, schema pointer, requirements, and tool names.
pub fn (s SkillSpec) validate() ! {
	if !ai.is_safe_id(s.name) || !ai.is_safe_id(s.version) || s.description == '' {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'skill name, version, and description must be valid')
	}
	if s.input_schema == unsafe { nil } || !s.input_schema.is_valid() {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'skill input_schema must be valid')
	}
	for req in s.requirements {
		req.validate()!
	}
	for tn in s.tool_names {
		if !ai.is_safe_id(tn) {
			return errors.new_literal(err_invalid_spec, .invalid_input, 'invalid tool name in skill spec')
		}
	}
}

// is_valid reports whether SkillReport is initialized.
pub fn (r &SkillReport) is_valid() bool {
	return r.initialized
}

// is_compatible reports whether all declared preconditions were satisfied.
pub fn (r &SkillReport) is_compatible() bool {
	return r.initialized && r.compatible
}

// missing_count returns the number of unsatisfied preconditions in SkillReport.
pub fn (r &SkillReport) missing_count() int {
	return r.missing_requirements.len
}

// missing_at returns the missing requirement description at index, or err_out_of_bounds.
pub fn (r &SkillReport) missing_at(index int) !string {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized skill report')
	}
	if index < 0 || index >= r.missing_requirements.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'missing requirement index out of bounds')
	}
	return r.missing_requirements[index]
}

// destroy releases SkillReport storage idempotently under -gc none.
pub fn (mut r SkillReport) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	free_str_owned(r.skill_name)
	free_str_owned(r.denial_reason)
	if r.missing_requirements.cap > 0 {
		unsafe { r.missing_requirements.free() }
	}
	r = SkillReport{}
}

// validate checks positive CatalogConfig capacity.
pub fn (c CatalogConfig) validate() ! {
	if c.max_skills <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_skills must be positive')
	}
}

// new_catalog creates an empty bounded SkillCatalog.
pub fn new_catalog(cfg CatalogConfig) !SkillCatalog {
	cfg.validate()!
	mut specs := []SkillSpec{cap: cfg.max_skills}
	unsafe { specs.flags.set(.noslices) }
	return SkillCatalog{
		initialized: true
		max_skills:  cfg.max_skills
		specs:       specs
	}
}

// is_valid reports whether SkillCatalog is initialized.
pub fn (c &SkillCatalog) is_valid() bool {
	return c.initialized
}

// len returns the number of registered skills.
pub fn (c &SkillCatalog) len() int {
	return c.specs.len
}

// register validates spec (rejecting duplicates) and inserts it atomically.
pub fn (mut c SkillCatalog) register(spec SkillSpec) ! {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized skill catalog')
	}
	spec.validate()!
	for existing in c.specs {
		if existing.name == spec.name {
			return errors.new_literal(err_duplicate_skill, .conflict, 'duplicate skill name')
		}
	}
	if c.specs.len >= c.max_skills {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'skill catalog capacity exceeded')
	}
	mut reqs := []Requirement{cap: spec.requirements.len}
	unsafe { reqs.flags.set(.noslices) }
	for r in spec.requirements {
		reqs << Requirement{
			kind:           r.kind
			name:           clone_str_owned(r.name)
			required_right: r.required_right
			max_data_class: r.max_data_class
		}
	}
	mut tnames := []string{cap: spec.tool_names.len}
	unsafe { tnames.flags.set(.noslices) }
	for tn in spec.tool_names {
		tnames << clone_str_owned(tn)
	}
	c.specs << SkillSpec{
		name:                    clone_str_owned(spec.name)
		version:                 clone_str_owned(spec.version)
		description:             clone_str_owned(spec.description)
		input_schema:            spec.input_schema
		requirements:            reqs
		tool_names:              tnames
		requires_human_approval: spec.requires_human_approval
	}
}

// describe returns a borrowed SkillSpecView for name, or err_not_found.
pub fn (c &SkillCatalog) describe(name string) !SkillSpecView {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized skill catalog')
	}
	for s in c.specs {
		if s.name == name {
			return SkillSpecView{
				name:                    s.name
				version:                 s.version
				description:             s.description
				requirement_count:       s.requirements.len
				tool_count:              s.tool_names.len
				requires_human_approval: s.requires_human_approval
			}
		}
	}
	return errors.new_literal(err_not_found, .not_found, 'skill not found')
}

// check_compatibility evaluates all requirements of name fail-closed without executing effects.
pub fn (c &SkillCatalog) check_compatibility(name string, available_rights u32, registered_tools []string, data_class ai.DataClass, offline_mode bool, has_approval bool) !SkillReport {
	if !c.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized skill catalog')
	}
	if data_class == .unset {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'data_class must not be unset')
	}
	mut found_idx := -1
	for i := 0; i < c.specs.len; i++ {
		if c.specs[i].name == name {
			found_idx = i
			break
		}
	}
	if found_idx < 0 {
		return errors.new_literal(err_not_found, .not_found, 'skill not found')
	}
	spec := c.specs[found_idx]
	cap_missing := spec.requirements.len + spec.tool_names.len + 1
	mut missing := []string{cap: cap_missing}
	unsafe { missing.flags.set(.noslices) }
	mut checked_tools := []string{cap: spec.requirements.len}
	unsafe { checked_tools.flags.set(.noslices) }
	mut ok := false
	defer {
		unsafe { (&array(&checked_tools)).free() }
		if !ok {
			if missing.cap > 0 {
				unsafe { missing.free() }
			}
		}
	}
	mut approval_recorded := false
	for req in spec.requirements {
		match req.kind {
			.capability_right {
				if (available_rights & req.required_right) != req.required_right {
					missing << make_missing_entry('missing_right:', req.name)
				}
			}
			.tool_registered {
				checked_tools << req.name
				if req.name !in registered_tools {
					missing << make_missing_entry('missing_tool:', req.name)
				}
			}
			.max_data_class {
				exceeds := ai.data_class_exceeds(data_class, req.max_data_class) or {
					errors.destroy_error(err)
					return errors.new_literal(err_invalid_spec, .invalid_input, 'invalid data class comparison')
				}
				if exceeds {
					missing << make_missing_entry('data_class_exceeded:', req.name)
				}
			}
			.offline_only {
				if !offline_mode {
					missing << make_missing_entry('offline_required:', req.name)
				}
			}
			.approval_required {
				if !has_approval {
					missing << make_missing_entry('approval_required:', req.name)
					approval_recorded = true
				}
			}
			.unset {
				return errors.new_literal(err_invalid_spec, .invalid_input, 'unset requirement kind')
			}
		}
	}
	if spec.requires_human_approval && !has_approval && !approval_recorded {
		missing << 'human_approval_required'.clone()
	}
	for tn in spec.tool_names {
		if tn !in checked_tools && tn !in registered_tools {
			missing << make_missing_entry('missing_tool:', tn)
		}
	}
	denial_reason := if missing.len == 0 { '' } else { clone_str_owned(missing[0]) }
	ok = true
	return SkillReport{
		skill_name:                 clone_str_owned(spec.name)
		compatible:                 missing.len == 0
		denial_reason:              denial_reason
		requires_external_approval: true
		initialized:                true
		missing_requirements:       missing
	}
}

// destroy releases SkillCatalog storage idempotently under -gc none.
pub fn (mut c SkillCatalog) destroy() {
	if !c.initialized {
		return
	}
	c.initialized = false
	for s in c.specs {
		free_str_owned(s.name)
		free_str_owned(s.version)
		free_str_owned(s.description)
		for r in s.requirements {
			free_str_owned(r.name)
		}
		if s.requirements.cap > 0 {
			unsafe { s.requirements.free() }
		}
		if s.tool_names.cap > 0 {
			unsafe { s.tool_names.free() }
		}
	}
	if c.specs.cap > 0 {
		unsafe { c.specs.free() }
	}
	c.specs = []SkillSpec{}
}
