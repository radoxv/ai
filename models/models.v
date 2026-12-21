// Module models implements local model manifest parsing, SHA-256 verification,
// license and quantization policy enforcement, and an atomic local ModelRegistry.
module models

import ai
import base.errors
import codec.json
import inspect
import tensor

// Local stable error codes for module ai.models (150100..150199).
pub const err_invalid_config = 150101
pub const err_uninitialized = 150102
pub const err_invalid_manifest = 150103
pub const err_digest_mismatch = 150104
pub const err_license_denied = 150105
pub const err_quantization_denied = 150106
pub const err_tokenizer_mismatch = 150107
pub const err_limit_exceeded = 150108
pub const err_duplicate_model = 150109
pub const err_not_found = 150110
pub const err_parse_failed = 150111
pub const err_not_implemented = 150199

// LicenseClass categorizes model distribution and commercial license terms.
// Zero value .unset fails closed.
pub enum LicenseClass {
	unset
	permissive_oss
	copyleft_oss
	open_weights_restricted
	proprietary_commercial
	research_only
}

// ModelLicense records SPDX identifier, class, origin, and usage rights.
pub struct ModelLicense {
pub:
	spdx_id                string
	class                  LicenseClass
	origin_url             string
	commercial_allowed     bool
	redistribution_allowed bool
}

// TensorSpec describes a named input or output tensor shape, dtype, order, and quantization.
pub struct TensorSpec {
pub:
	name         string
	shape        tensor.Shape
	dtype        tensor.DType
	order        tensor.MemoryOrder
	quantization ai.QuantizationKind
}

// ProviderCapability declares supported model-execution features of a backend provider.
pub struct ProviderCapability {
pub:
	supports_tensor_inference  bool
	supports_token_generation  bool
	supports_quantized         bool
	supports_streaming         bool
	deterministic_same_hw_only bool
}

// ProviderDescriptor identifies a concrete execution provider and its capabilities.
pub struct ProviderDescriptor {
pub:
	id           string
	version      string
	backend_name string
	capabilities ProviderCapability
}

// Manifest declares model identity, artifact SHA-256 digest, tokenizer pin,
// quantization, license, and tensor I/O specifications.
pub struct Manifest {
pub:
	model_id            string
	version             string
	format_version      u32
	artifact_digest     inspect.Digest
	artifact_size_bytes u64
	tokenizer_id        string
	tokenizer_digest    inspect.Digest
	quantization        ai.QuantizationKind
	license             ModelLicense
	inputs              []TensorSpec
	outputs             []TensorSpec
	max_context_tokens  u32
mut:
	owned bool
}

// CommercialUsePolicy explicitly governs commercial-license requirements. Zero value .unset fails closed.
pub enum CommercialUsePolicy {
	unset
	require_commercial_allowed
	allow_non_commercial
}

// ModelPolicy defines fail-closed admission rules enforced strictly before model load.
// SHA-256 artifact digest verification is always unconditional.
// A non-empty allowed_spdx_ids adds an exact, case-sensitive match requirement.
pub struct ModelPolicy {
pub:
	allowed_licenses      []LicenseClass
	allowed_spdx_ids      []string
	allowed_quantizations []ai.QuantizationKind
	commercial_policy     CommercialUsePolicy
	max_artifact_bytes    u64
	max_manifest_bytes    u64
	expected_tokenizer_id string
}

// ModelRef is an immutable reference to a policy-verified model artifact.
pub struct ModelRef {
pub:
	model_id         string
	version          string
	artifact_digest  inspect.Digest
	tokenizer_digest inspect.Digest
	quantization     ai.QuantizationKind
	license_class    LicenseClass
mut:
	initialized bool
	owned       bool
}

// RegistryConfig configures the bounded local ModelRegistry.
pub struct RegistryConfig {
pub:
	max_models int
}

// ModelRegistry stores policy-verified local model manifests indexed by model_id.
pub struct ModelRegistry {
mut:
	initialized bool
	max_models  int
	entries     []Manifest
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn hex_nibble_val(b u8) int {
	if b >= `0` && b <= `9` {
		return int(b - `0`)
	}
	if b >= `a` && b <= `f` {
		return int(b - `a` + 10)
	}
	if b >= `A` && b <= `F` {
		return int(b - `A` + 10)
	}
	return -1
}

fn parse_digest_str(s string) !inspect.Digest {
	mut off := 0
	if s.len == 71 {
		if !s.starts_with('sha256:') {
			return errors.new_literal(err_parse_failed, .invalid_input, 'invalid digest prefix')
		}
		off = 7
	} else if s.len != 64 {
		return errors.new_literal(err_parse_failed, .invalid_input, 'digest must be 64 hex chars or sha256: prefixed')
	}
	mut buf := []u8{len: 64, cap: 64}
	defer {
		unsafe { buf.free() }
	}
	for i := 0; i < 64; i++ {
		b := s[off + i]
		if hex_nibble_val(b) < 0 {
			return errors.new_literal(err_parse_failed, .invalid_input, 'digest contains non-hex character')
		}
		buf[i] = b
	}
	hex_str := buf.bytestr()
	defer {
		unsafe { hex_str.free() }
	}
	d := inspect.digest_from_hex(hex_str) or {
		errors.destroy_error(err)
		return errors.new_literal(err_parse_failed, .invalid_input, 'invalid digest hex')
	}
	return d
}

fn parse_quantization_str(s string) !ai.QuantizationKind {
	return match s {
		'fp64' { ai.QuantizationKind.fp64 }
		'fp32' { ai.QuantizationKind.fp32 }
		'fp16' { ai.QuantizationKind.fp16 }
		'bf16' { ai.QuantizationKind.bf16 }
		'int8_symmetric' { ai.QuantizationKind.int8_symmetric }
		'int8_affine' { ai.QuantizationKind.int8_affine }
		'uint8_affine' { ai.QuantizationKind.uint8_affine }
		'int4_block' { ai.QuantizationKind.int4_block }
		'custom_provider' { ai.QuantizationKind.custom_provider }
		else { errors.new_literal(err_parse_failed, .invalid_input, 'unknown quantization kind') }
	}
}

fn parse_license_class_str(s string) !LicenseClass {
	return match s {
		'permissive_oss' { LicenseClass.permissive_oss }
		'copyleft_oss' { LicenseClass.copyleft_oss }
		'open_weights_restricted' { LicenseClass.open_weights_restricted }
		'proprietary_commercial' { LicenseClass.proprietary_commercial }
		'research_only' { LicenseClass.research_only }
		else { errors.new_literal(err_parse_failed, .invalid_input, 'unknown license class') }
	}
}

fn parse_dtype_str(s string) !tensor.DType {
	return match s {
		'f64' { tensor.DType.f64 }
		'f32' { tensor.DType.f32 }
		'i64' { tensor.DType.i64 }
		'i32' { tensor.DType.i32 }
		'i16' { tensor.DType.i16 }
		'i8' { tensor.DType.i8 }
		'u64' { tensor.DType.u64 }
		'u32' { tensor.DType.u32 }
		'u16' { tensor.DType.u16 }
		'u8' { tensor.DType.u8 }
		'bool', 'boolean' { tensor.DType.boolean }
		else { errors.new_literal(err_parse_failed, .invalid_input, 'unknown tensor dtype') }
	}
}

fn parse_memory_order_str(s string) !tensor.MemoryOrder {
	return match s {
		'row_major' { tensor.MemoryOrder.row_major }
		'col_major' { tensor.MemoryOrder.col_major }
		else { errors.new_literal(err_parse_failed, .invalid_input, 'unknown memory order') }
	}
}

fn view_string(obj json.JsonView, key string) !string {
	v := obj.get(key) or {
		return errors.new_literal(err_parse_failed, .invalid_input, 'missing required string field')
	}
	if v.kind() != .string_val {
		return errors.new_literal(err_parse_failed, .invalid_input, 'expected string field')
	}
	return v.as_string() or {
		errors.destroy_error(err)
		return errors.new_literal(err_parse_failed, .invalid_input, 'invalid string field')
	}
}

fn view_u64(obj json.JsonView, key string) !u64 {
	v := obj.get(key) or {
		return errors.new_literal(err_parse_failed, .invalid_input, 'missing required integer field')
	}
	if v.kind() != .number_val {
		return errors.new_literal(err_parse_failed, .invalid_input, 'expected integer field')
	}
	return v.as_u64() or {
		errors.destroy_error(err)
		return errors.new_literal(err_parse_failed, .invalid_input, 'invalid unsigned integer field')
	}
}

fn view_bool(obj json.JsonView, key string) !bool {
	v := obj.get(key) or {
		return errors.new_literal(err_parse_failed, .invalid_input, 'missing required boolean field')
	}
	if v.kind() != .bool_val {
		return errors.new_literal(err_parse_failed, .invalid_input, 'expected boolean field')
	}
	return v.as_bool() or {
		errors.destroy_error(err)
		return errors.new_literal(err_parse_failed, .invalid_input, 'invalid boolean field')
	}
}

fn parse_tensor_specs(obj json.JsonView, key string) ![]TensorSpec {
	arr := obj.get(key) or { return []TensorSpec{} }
	if arr.kind() != .array_val {
		return errors.new_literal(err_parse_failed, .invalid_input, 'expected tensor spec array')
	}
	n := arr.len()
	mut specs := []TensorSpec{cap: n}
	mut ok := false
	defer {
		if !ok {
			for sp in specs {
				free_str_owned(sp.name)
			}
			if specs.cap > 0 {
				unsafe { specs.free() }
			}
		}
	}
	for i := 0; i < n; i++ {
		item := arr.at(i) or {
			return errors.new_literal(err_parse_failed, .invalid_input, 'missing tensor spec element')
		}
		if item.kind() != .object_val {
			return errors.new_literal(err_parse_failed, .invalid_input, 'tensor spec must be object')
		}
		mut tname := view_string(item, 'name')!
		mut name_owned := true
		defer {
			if name_owned {
				free_str_owned(tname)
			}
		}
		shape_v := item.get('shape') or {
			return errors.new_literal(err_parse_failed, .invalid_input, 'missing tensor shape')
		}
		if shape_v.kind() != .array_val {
			return errors.new_literal(err_parse_failed, .invalid_input, 'tensor shape must be array')
		}
		ndim := shape_v.len()
		mut dims := []i64{len: ndim, cap: ndim}
		defer {
			if dims.cap > 0 {
				unsafe { dims.free() }
			}
		}
		for d := 0; d < ndim; d++ {
			dv := shape_v.at(d) or {
				return errors.new_literal(err_parse_failed, .invalid_input, 'missing shape dim')
			}
			dims[d] = dv.as_i64() or {
				errors.destroy_error(err)
				return errors.new_literal(err_parse_failed, .invalid_input, 'invalid shape dim')
			}
		}
		shp := tensor.new_shape_i64(dims) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_manifest, .invalid_input, 'invalid tensor shape')
		}
		dtype_s := view_string(item, 'dtype')!
		dtype := parse_dtype_str(dtype_s) or {
			free_str_owned(dtype_s)
			return err
		}
		free_str_owned(dtype_s)
		order_s := view_string(item, 'order')!
		order := parse_memory_order_str(order_s) or {
			free_str_owned(order_s)
			return err
		}
		free_str_owned(order_s)
		quant_s := view_string(item, 'quantization')!
		quant := parse_quantization_str(quant_s) or {
			free_str_owned(quant_s)
			return err
		}
		free_str_owned(quant_s)
		name_owned = false
		specs << TensorSpec{
			name:         tname
			shape:        shp
			dtype:        dtype
			order:        order
			quantization: quant
		}
	}
	ok = true
	return specs
}

fn is_printable_spdx_id(id string) bool {
	if id == '' {
		return false
	}
	for b in id {
		if b < 0x20 || b > 0x7e {
			return false
		}
	}
	return true
}

// validate verifies required ModelLicense fields and printable ASCII in spdx_id.
pub fn (l ModelLicense) validate() ! {
	if l.spdx_id == '' || l.origin_url == '' || l.class == .unset {
		return errors.new_literal(err_invalid_manifest, .invalid_input, 'model license requires spdx_id, origin_url, and class')
	}
	if !is_printable_spdx_id(l.spdx_id) {
		return errors.new_literal(err_invalid_manifest, .invalid_input, 'model license spdx_id must be printable ASCII')
	}
}

// validate verifies TensorSpec name, shape, dtype, order, and quantization.
pub fn (s TensorSpec) validate() ! {
	if !ai.is_safe_id(s.name) || !s.shape.is_valid() || !s.dtype.is_valid() || s.order == .unset
		|| s.quantization == .unset {
		return errors.new_literal(err_invalid_manifest, .invalid_input, 'invalid tensor specification')
	}
}

// validate verifies ProviderDescriptor identity fields.
pub fn (p ProviderDescriptor) validate() ! {
	if !ai.is_safe_id(p.id) || !ai.is_safe_id(p.version) || !ai.is_safe_id(p.backend_name) {
		return errors.new_literal(err_invalid_manifest, .invalid_input, 'invalid provider descriptor')
	}
}

// validate verifies all Manifest fields, digests, license, and tensor specs.
pub fn (m Manifest) validate() ! {
	if !ai.is_safe_id(m.model_id) || !ai.is_safe_id(m.version) || m.format_version == 0
		|| !m.artifact_digest.is_valid() || m.artifact_size_bytes == 0
		|| !ai.is_safe_id(m.tokenizer_id) || !m.tokenizer_digest.is_valid()
		|| m.quantization == .unset || m.max_context_tokens == 0 {
		return errors.new_literal(err_invalid_manifest, .invalid_input, 'invalid model manifest fields')
	}
	m.license.validate()!
	for spec in m.inputs {
		spec.validate()!
	}
	for spec in m.outputs {
		spec.validate()!
	}
}

// destroy releases owned Manifest allocations idempotently under -gc none.
pub fn (mut m Manifest) destroy() {
	if !m.owned {
		return
	}
	m.owned = false
	free_str_owned(m.model_id)
	free_str_owned(m.version)
	free_str_owned(m.tokenizer_id)
	free_str_owned(m.license.spdx_id)
	free_str_owned(m.license.origin_url)
	for spec in m.inputs {
		free_str_owned(spec.name)
	}
	if m.inputs.cap > 0 {
		unsafe { m.inputs.free() }
	}
	for spec in m.outputs {
		free_str_owned(spec.name)
	}
	if m.outputs.cap > 0 {
		unsafe { m.outputs.free() }
	}
	m = Manifest{}
}

// parse_manifest_json parses a bounded JSON manifest under explicit JsonLimits.
pub fn parse_manifest_json(raw []u8, limits json.JsonLimits) !Manifest {
	limits.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid json limits')
	}
	if u64(raw.len) > limits.max_bytes {
		return errors.new_literal(err_parse_failed, .limit_exceeded, 'manifest json exceeds max_bytes')
	}
	mut docs := []json.JsonDocument{len: 1, cap: 1}
	docs[0] = json.parse(raw, limits, .reject) or {
		unsafe { docs.free() }
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == json.err_limit_exceeded || code == json.err_depth_exceeded {
			return errors.new_literal(err_parse_failed, .limit_exceeded, 'manifest json exceeds limits')
		}
		return errors.new_literal(err_parse_failed, .invalid_input, 'manifest json parse failed')
	}
	root := docs[0].root() or {
		errors.destroy_error(err)
		docs[0].destroy()
		unsafe { docs.free() }
		return errors.new_literal(err_parse_failed, .invalid_input, 'missing manifest json root')
	}
	if root.kind() != .object_val {
		docs[0].destroy()
		unsafe { docs.free() }
		return errors.new_literal(err_parse_failed, .invalid_input, 'manifest json root must be object')
	}
	out := parse_manifest_from_root(root) or {
		docs[0].destroy()
		unsafe { docs.free() }
		return err
	}
	docs[0].destroy()
	unsafe { docs.free() }
	return out
}

fn parse_manifest_from_root(root json.JsonView) !Manifest {
	mut model_id := ''
	mut version := ''
	mut art_dig_s := ''
	mut tok_id := ''
	mut tok_dig_s := ''
	mut quant_s := ''
	mut spdx_id := ''
	mut lic_class_s := ''
	mut origin_url := ''
	mut inputs := []TensorSpec{}
	mut outputs := []TensorSpec{}
	mut ok := false
	defer {
		if !ok {
			free_str_owned(model_id)
			free_str_owned(version)
			free_str_owned(art_dig_s)
			free_str_owned(tok_id)
			free_str_owned(tok_dig_s)
			free_str_owned(quant_s)
			free_str_owned(spdx_id)
			free_str_owned(lic_class_s)
			free_str_owned(origin_url)
			for sp in inputs {
				free_str_owned(sp.name)
			}
			if inputs.cap > 0 {
				unsafe { inputs.free() }
			}
			for sp in outputs {
				free_str_owned(sp.name)
			}
			if outputs.cap > 0 {
				unsafe { outputs.free() }
			}
		}
	}

	model_id = view_string(root, 'model_id')!
	version = view_string(root, 'version')!
	fmt_u64 := view_u64(root, 'format_version')!
	if fmt_u64 == 0 || fmt_u64 > u64(max_u32) {
		return errors.new_literal(err_invalid_manifest, .invalid_input, 'format_version out of range')
	}
	art_dig_s = view_string(root, 'artifact_digest')!
	art_dig := parse_digest_str(art_dig_s)!
	free_str_owned(art_dig_s)
	art_dig_s = ''

	art_size := view_u64(root, 'artifact_size_bytes')!
	tok_id = view_string(root, 'tokenizer_id')!
	tok_dig_s = view_string(root, 'tokenizer_digest')!
	tok_dig := parse_digest_str(tok_dig_s)!
	free_str_owned(tok_dig_s)
	tok_dig_s = ''

	quant_s = view_string(root, 'quantization')!
	quant := parse_quantization_str(quant_s)!
	free_str_owned(quant_s)
	quant_s = ''

	lic_v := root.get('license') or {
		return errors.new_literal(err_parse_failed, .invalid_input, 'missing license object')
	}
	if lic_v.kind() != .object_val {
		return errors.new_literal(err_parse_failed, .invalid_input, 'license must be object')
	}
	spdx_id = view_string(lic_v, 'spdx_id')!
	lic_class_s = view_string(lic_v, 'class')!
	lic_class := parse_license_class_str(lic_class_s)!
	free_str_owned(lic_class_s)
	lic_class_s = ''

	origin_url = view_string(lic_v, 'origin_url')!
	commercial_allowed := view_bool(lic_v, 'commercial_allowed')!
	redistribution_allowed := view_bool(lic_v, 'redistribution_allowed')!
	max_ctx_u64 := view_u64(root, 'max_context_tokens')!
	if max_ctx_u64 == 0 || max_ctx_u64 > u64(max_u32) {
		return errors.new_literal(err_invalid_manifest, .invalid_input, 'max_context_tokens out of range')
	}
	inputs = parse_tensor_specs(root, 'inputs')!
	outputs = parse_tensor_specs(root, 'outputs')!

	out := Manifest{
		model_id:            model_id
		version:             version
		format_version:      u32(fmt_u64)
		artifact_digest:     art_dig
		artifact_size_bytes: art_size
		tokenizer_id:        tok_id
		tokenizer_digest:    tok_dig
		quantization:        quant
		license:             ModelLicense{
			spdx_id:                spdx_id
			class:                  lic_class
			origin_url:             origin_url
			commercial_allowed:     commercial_allowed
			redistribution_allowed: redistribution_allowed
		}
		inputs:              inputs
		outputs:             outputs
		max_context_tokens:  u32(max_ctx_u64)
		owned:               true
	}
	out.validate()!
	ok = true
	return out
}

// validate verifies that ModelPolicy allowlists and byte ceilings are explicitly configured.
pub fn (p ModelPolicy) validate() ! {
	if p.allowed_licenses.len == 0 || p.allowed_quantizations.len == 0
		|| p.commercial_policy == .unset || p.max_artifact_bytes == 0 || p.max_manifest_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'model policy requires non-empty allowlists and positive limits')
	}
	for lc in p.allowed_licenses {
		if lc == .unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'model policy allowed_licenses must not contain .unset')
		}
	}
	for id in p.allowed_spdx_ids {
		if !is_printable_spdx_id(id) {
			return errors.new_literal(err_invalid_config, .invalid_input, 'model policy allowed_spdx_ids must contain non-empty printable ASCII')
		}
	}
	for q in p.allowed_quantizations {
		if q == .unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'model policy allowed_quantizations must not contain .unset')
		}
	}
}

// clone returns an independent deep-cloned owned Manifest.
pub fn (m Manifest) clone() Manifest {
	mut inputs_copy := []TensorSpec{len: m.inputs.len, cap: m.inputs.len}
	for i := 0; i < m.inputs.len; i++ {
		sp := m.inputs[i]
		inputs_copy[i] = TensorSpec{
			name:         clone_str_owned(sp.name)
			shape:        sp.shape
			dtype:        sp.dtype
			order:        sp.order
			quantization: sp.quantization
		}
	}
	mut outputs_copy := []TensorSpec{len: m.outputs.len, cap: m.outputs.len}
	for i := 0; i < m.outputs.len; i++ {
		sp := m.outputs[i]
		outputs_copy[i] = TensorSpec{
			name:         clone_str_owned(sp.name)
			shape:        sp.shape
			dtype:        sp.dtype
			order:        sp.order
			quantization: sp.quantization
		}
	}
	return Manifest{
		model_id:            clone_str_owned(m.model_id)
		version:             clone_str_owned(m.version)
		format_version:      m.format_version
		artifact_digest:     m.artifact_digest
		artifact_size_bytes: m.artifact_size_bytes
		tokenizer_id:        clone_str_owned(m.tokenizer_id)
		tokenizer_digest:    m.tokenizer_digest
		quantization:        m.quantization
		license:             ModelLicense{
			spdx_id:                clone_str_owned(m.license.spdx_id)
			class:                  m.license.class
			origin_url:             clone_str_owned(m.license.origin_url)
			commercial_allowed:     m.license.commercial_allowed
			redistribution_allowed: m.license.redistribution_allowed
		}
		inputs:              inputs_copy
		outputs:             outputs_copy
		max_context_tokens:  m.max_context_tokens
		owned:               true
	}
}

// verify_manifest checks manifest and artifact_bytes (unconditional SHA-256) against policy before loading.
pub fn verify_manifest(manifest Manifest, artifact_bytes []u8, policy ModelPolicy) !ModelRef {
	actual_digest := ai.digest_bytes(artifact_bytes)
	return verify_manifest_digest(manifest, actual_digest, u64(artifact_bytes.len), policy)
}

// verify_manifest_digest checks a precomputed SHA-256 digest and byte count against the manifest and policy.
// The caller must measure both from the same pinned file descriptor used to load the model, and prevent
// modification between measurement and loading. Do not verify one descriptor and reopen by path to load.
pub fn verify_manifest_digest(manifest Manifest, artifact_digest inspect.Digest, artifact_size_bytes u64, policy ModelPolicy) !ModelRef {
	policy.validate()!
	manifest.validate()!
	if artifact_size_bytes > policy.max_artifact_bytes
		|| manifest.artifact_size_bytes > policy.max_artifact_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'artifact size exceeds policy max_artifact_bytes')
	}
	if !artifact_digest.is_valid() || artifact_size_bytes != manifest.artifact_size_bytes
		|| !artifact_digest.equal(manifest.artifact_digest) {
		return errors.new_literal(err_digest_mismatch, .corrupt, 'artifact sha-256 digest or size mismatch')
	}
	mut lic_ok := false
	for lc in policy.allowed_licenses {
		if lc == manifest.license.class {
			lic_ok = true
			break
		}
	}
	if !lic_ok {
		return errors.new_literal(err_license_denied, .conflict, 'model license class denied by policy')
	}
	if policy.allowed_spdx_ids.len > 0 && manifest.license.spdx_id !in policy.allowed_spdx_ids {
		return errors.new_literal(err_license_denied, .conflict, 'model license SPDX ID denied by policy')
	}
	if policy.commercial_policy == .require_commercial_allowed
		&& !manifest.license.commercial_allowed {
		return errors.new_literal(err_license_denied, .conflict, 'commercial use not allowed by model license')
	}
	mut quant_ok := false
	for q in policy.allowed_quantizations {
		if q == manifest.quantization {
			quant_ok = true
			break
		}
	}
	if !quant_ok {
		return errors.new_literal(err_quantization_denied, .invalid_input, 'model quantization denied by policy')
	}
	if policy.expected_tokenizer_id != '' && manifest.tokenizer_id != policy.expected_tokenizer_id {
		return errors.new_literal(err_tokenizer_mismatch, .conflict, 'model tokenizer_id mismatch')
	}
	return ModelRef{
		model_id:         clone_str_owned(manifest.model_id)
		version:          clone_str_owned(manifest.version)
		artifact_digest:  manifest.artifact_digest
		tokenizer_digest: manifest.tokenizer_digest
		quantization:     manifest.quantization
		license_class:    manifest.license.class
		initialized:      true
		owned:            true
	}
}

// is_valid reports whether ModelRef refers to an initialized verified model.
pub fn (r ModelRef) is_valid() bool {
	return r.initialized && r.artifact_digest.is_valid() && r.quantization != .unset
		&& r.license_class != .unset
}

// clone returns an independent deep-cloned owned ModelRef.
pub fn (r ModelRef) clone() ModelRef {
	if !r.initialized {
		return ModelRef{}
	}
	return ModelRef{
		model_id:         clone_str_owned(r.model_id)
		version:          clone_str_owned(r.version)
		artifact_digest:  r.artifact_digest
		tokenizer_digest: r.tokenizer_digest
		quantization:     r.quantization
		license_class:    r.license_class
		initialized:      true
		owned:            true
	}
}

// destroy releases owned ModelRef strings idempotently under -gc none.
pub fn (mut r ModelRef) destroy() {
	if !r.owned {
		r.initialized = false
		return
	}
	r.owned = false
	r.initialized = false
	free_str_owned(r.model_id)
	free_str_owned(r.version)
	r = ModelRef{}
}

// validate checks RegistryConfig capacity bounds.
pub fn (c RegistryConfig) validate() ! {
	if c.max_models <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'registry max_models must be positive')
	}
}

// new_registry constructs an empty bounded local ModelRegistry.
pub fn new_registry(cfg RegistryConfig) !ModelRegistry {
	cfg.validate()!
	return ModelRegistry{
		initialized: true
		max_models:  cfg.max_models
		entries:     []Manifest{cap: cfg.max_models}
	}
}

// is_valid reports whether ModelRegistry has been initialized.
pub fn (r &ModelRegistry) is_valid() bool {
	return r.initialized
}

// len returns the number of admitted models in the registry.
pub fn (r &ModelRegistry) len() int {
	return r.entries.len
}

// contains reports whether a model with model_id is currently registered.
pub fn (r &ModelRegistry) contains(model_id string) bool {
	if !r.initialized {
		return false
	}
	for e in r.entries {
		if e.model_id == model_id {
			return true
		}
	}
	return false
}

// admit verifies manifest and artifact bytes against policy and inserts atomically.
pub fn (mut r ModelRegistry) admit(manifest Manifest, artifact_bytes []u8, policy ModelPolicy) !ModelRef {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'model registry is not initialized')
	}
	mut mref := verify_manifest(manifest, artifact_bytes, policy)!
	mut ok := false
	defer {
		if !ok {
			mref.destroy()
		}
	}
	if r.contains(manifest.model_id) {
		return errors.new_literal(err_duplicate_model, .conflict, 'duplicate model_id in registry')
	}
	if r.entries.len >= r.max_models {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'model registry capacity exceeded')
	}
	cloned := manifest.clone()
	r.entries << cloned
	ok = true
	return mref
}

// find returns a cloned ModelRef for model_id, or none if absent.
pub fn (r &ModelRegistry) find(model_id string) ?ModelRef {
	if !r.initialized {
		return none
	}
	for e in r.entries {
		if e.model_id == model_id {
			return ModelRef{
				model_id:         clone_str_owned(e.model_id)
				version:          clone_str_owned(e.version)
				artifact_digest:  e.artifact_digest
				tokenizer_digest: e.tokenizer_digest
				quantization:     e.quantization
				license_class:    e.license.class
				initialized:      true
				owned:            true
			}
		}
	}
	return none
}

// manifest_of returns a deep-cloned owned Manifest for model_id, or err_not_found.
pub fn (r &ModelRegistry) manifest_of(model_id string) !Manifest {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'model registry is not initialized')
	}
	for e in r.entries {
		if e.model_id == model_id {
			return e.clone()
		}
	}
	return errors.new_literal(err_not_found, .not_found, 'model_id not found in registry')
}

// remove deletes model_id from the registry, returning err_not_found if absent.
pub fn (mut r ModelRegistry) remove(model_id string) ! {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'model registry is not initialized')
	}
	for i := 0; i < r.entries.len; i++ {
		if r.entries[i].model_id == model_id {
			mut entry := r.entries[i]
			entry.destroy()
			r.entries.delete(i)
			return
		}
	}
	return errors.new_literal(err_not_found, .not_found, 'model_id not found in registry')
}

// destroy releases all owned manifests in ModelRegistry idempotently under -gc none.
pub fn (mut r ModelRegistry) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	for i := 0; i < r.entries.len; i++ {
		r.entries[i].destroy()
	}
	if r.entries.cap > 0 {
		unsafe { r.entries.free() }
	}
	r.entries = []Manifest{}
}
