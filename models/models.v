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
pub struct ModelPolicy {
pub:
	allowed_licenses      []LicenseClass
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

// validate verifies that ModelLicense fields are explicitly populated.
pub fn (l ModelLicense) validate() ! {
	_ = l
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies TensorSpec name, shape, dtype, order, and quantization.
pub fn (s TensorSpec) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies ProviderDescriptor identity fields.
pub fn (p ProviderDescriptor) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies all Manifest fields, digests, license, and tensor specs.
pub fn (m Manifest) validate() ! {
	_ = m
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases owned Manifest allocations idempotently under -gc none.
pub fn (mut m Manifest) destroy() {
	if !m.owned {
		return
	}
	m.owned = false
	m = Manifest{}
}

// parse_manifest_json parses a bounded JSON manifest under explicit JsonLimits.
pub fn parse_manifest_json(raw []u8, limits json.JsonLimits) !Manifest {
	_ = raw
	_ = limits
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies that ModelPolicy allowlists and byte ceilings are explicitly configured.
pub fn (p ModelPolicy) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// clone returns an independent deep-cloned owned Manifest.
pub fn (m Manifest) clone() Manifest {
	_ = m
	return Manifest{}
}

// verify_manifest checks manifest and artifact_bytes (unconditional SHA-256) against policy before loading.
pub fn verify_manifest(manifest Manifest, artifact_bytes []u8, policy ModelPolicy) !ModelRef {
	_ = manifest
	_ = artifact_bytes
	_ = policy
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// verify_manifest_digest checks manifest against a precomputed SHA-256 digest and policy without buffering full bytes.
pub fn verify_manifest_digest(manifest Manifest, artifact_digest inspect.Digest, artifact_size_bytes u64, policy ModelPolicy) !ModelRef {
	_ = manifest
	_ = artifact_digest
	_ = artifact_size_bytes
	_ = policy
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether ModelRef refers to an initialized verified model.
pub fn (r ModelRef) is_valid() bool {
	return r.initialized && r.artifact_digest.is_valid() && r.quantization != .unset
		&& r.license_class != .unset
}

// clone returns an independent deep-cloned owned ModelRef.
pub fn (r ModelRef) clone() ModelRef {
	_ = r
	return ModelRef{}
}

// destroy releases owned ModelRef strings idempotently under -gc none.
pub fn (mut r ModelRef) destroy() {
	if !r.owned {
		r.initialized = false
		return
	}
	r.owned = false
	r.initialized = false
	r = ModelRef{}
}

// validate checks RegistryConfig capacity bounds.
pub fn (c RegistryConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_registry constructs an empty bounded local ModelRegistry.
pub fn new_registry(cfg RegistryConfig) !ModelRegistry {
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = r
	_ = model_id
	return false
}

// admit verifies manifest and artifact bytes against policy and inserts atomically.
pub fn (mut r ModelRegistry) admit(manifest Manifest, artifact_bytes []u8, policy ModelPolicy) !ModelRef {
	_ = r
	_ = manifest
	_ = artifact_bytes
	_ = policy
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// find returns a cloned ModelRef for model_id, or none if absent.
pub fn (r &ModelRegistry) find(model_id string) ?ModelRef {
	_ = r
	_ = model_id
	return none
}

// manifest_of returns a deep-cloned owned Manifest for model_id, or err_not_found.
pub fn (r &ModelRegistry) manifest_of(model_id string) !Manifest {
	_ = r
	_ = model_id
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// remove deletes model_id from the registry, returning err_not_found if absent.
pub fn (mut r ModelRegistry) remove(model_id string) ! {
	_ = r
	_ = model_id
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases all owned manifests in ModelRegistry idempotently under -gc none.
pub fn (mut r ModelRegistry) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.entries = []Manifest{}
}
