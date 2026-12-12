// Module skills provides a declarative catalog of AI skill specifications,
// verifiable capability/tool/data-class preconditions, and compatibility
// reporting with zero direct OS or physical resource access.
module skills

import ai
import base.errors
import codec.schema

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
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies SkillSpec identifiers, schema pointer, requirements, and tool names.
pub fn (s SkillSpec) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = r
	_ = index
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases SkillReport storage idempotently under -gc none.
pub fn (mut r SkillReport) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.missing_requirements = []string{}
}

// validate checks positive CatalogConfig capacity.
pub fn (c CatalogConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_catalog creates an empty bounded SkillCatalog.
pub fn new_catalog(cfg CatalogConfig) !SkillCatalog {
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = c
	_ = spec
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// describe returns a borrowed SkillSpecView for name, or err_not_found.
pub fn (c &SkillCatalog) describe(name string) !SkillSpecView {
	_ = c
	_ = name
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// check_compatibility evaluates all requirements of name fail-closed without executing effects.
pub fn (c &SkillCatalog) check_compatibility(name string, available_rights u32, registered_tools []string, data_class ai.DataClass, offline_mode bool, has_approval bool) !SkillReport {
	_ = c
	_ = name
	_ = available_rights
	_ = registered_tools
	_ = data_class
	_ = offline_mode
	_ = has_approval
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases SkillCatalog storage idempotently under -gc none.
pub fn (mut c SkillCatalog) destroy() {
	if !c.initialized {
		return
	}
	c.initialized = false
	c.specs = []SkillSpec{}
}
