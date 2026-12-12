# Module Specification — `ai.models`

- **Catalog surface:** `ai.models` (P1)
- **Layer:** 1 (`models/`)
- **Error range:** `150100..150199`
- **Runtime imports:** `ai`, `base.errors`, `codec.json`, `inspect`, `memory`, `security.primitives`, `tensor`

## Responsibilities

Local model registry, versioned model manifests, tensor I/O specs, license
governance, provider descriptors, and strict hash-and-policy verification
before admission/loading.

## Public API

- `LicenseClass`, `CommercialUsePolicy`, `ModelLicense` (`validate() !`)
- `TensorSpec` (`validate() !` over `tensor.Shape`, `tensor.DType`, `tensor.MemoryOrder`, `ai.QuantizationKind`)
- `ProviderCapability`, `ProviderDescriptor` (`validate() !`)
- `Manifest` (`validate() !`, `clone()`, `destroy()`, `parse_manifest_json(raw []u8, limits json.JsonLimits) !Manifest`)
- `ModelPolicy` (`validate() !`; SHA-256 verification is always unconditional)
- `ModelRef` (`is_valid() bool`, `clone()`, `destroy()`), `verify_manifest`, `verify_manifest_digest`
- `RegistryConfig` (`validate() !`), `ModelRegistry` (`new_registry`, `admit`, `find`, `manifest_of`, `contains`, `len`, `remove`, `destroy`)

## Invariants & Ownership

- SHA-256 artifact digest, artifact byte limit, license allowlist, commercial-use requirement, quantization allowlist, and tokenizer compatibility are verified **before** admitting a model into `ModelRegistry`.
- Rejected admissions never mutate registry state (error atomicity).
- Manifest JSON parsing enforces explicit `codec.json.JsonLimits` and `.reject` duplicate keys.
- `ModelRegistry` owns deep-cloned entries; `destroy()` frees all stored strings and specs idempotently.
