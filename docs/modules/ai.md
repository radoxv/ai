# Module Specification — `ai` (Root Vocabulary)

- **Layer:** 0 (root module, `ai.v`)
- **Error range:** `150000..150099`
- **Runtime imports:** `base.context as bctx`, `base.errors`, `base.resources`, `inspect`, `memory`, `security.primitives`

## Responsibilities

Provides the shared foundational value types, monotonic taint/provenance
lattice, token-usage accounting, SHA-256 digest helpers, context validation
helper, and honest global boundary predicates reused across all 21 submodules.

## Public API

- `pub const version = '0.1.1'`
- `TrustOrigin` (`.unset`, `.system_policy`, `.verified_manifest`, `.user_input`, `.retrieved_document`, `.tool_output`, `.model_output`, `.physical_sensor`, `.synthetic_simulation`) + `is_untrusted(o TrustOrigin) bool`
- `DataClass` (`.unset`, `.public_data`, `.internal`, `.confidential`, `.restricted_pii`, `.secret`) + `data_class_rank(c DataClass) int`, `data_class_exceeds(actual DataClass, max_allowed DataClass) !bool`
- `QuantizationKind` (`.unset`, `.fp64`, `.fp32`, `.fp16`, `.bf16`, `.int8_symmetric`, `.int8_affine`, `.uint8_affine`, `.int4_block`, `.custom_provider`) + `quantization_name(q QuantizationKind) string`
- `ProvenanceTag` + `.validate() !`, `combine_provenance(a ProvenanceTag, b ProvenanceTag) !ProvenanceTag`
- `UntrustedText` / `UntrustedBytes` (explicit provenance-tagged payloads with idempotent `destroy()`)
- `TokenUsage` + `new_token_usage(...) !TokenUsage`, `checked_add(other TokenUsage) !TokenUsage`
- `is_safe_id(s string) bool`, `digest_bytes(data []u8) inspect.Digest`, `format_sha256_prefixed_into(d inspect.Digest, mut dst []u8) !int`, `check_ctx(ctx &bctx.Context, err_invalid int, err_canceled int, err_timeout int) !`
- Honest boundary predicates: `has_ambient_authority() == false`, `has_physical_actuation_authority() == false`, `is_drift_release_gate() == false`, `guarantees_cross_hardware_determinism() == false`

## Invariants & Ownership

- `combine_provenance` enforces a monotonic lattice: combining any trusted tag with an untrusted tag always produces an untrusted tag and the higher `DataClass`; cross-tenant combination fails closed (`err_tenant_mismatch`).
- `UntrustedText` and `UntrustedBytes` created via `new_owned_*` own their backing memory and release it idempotently in `destroy()`.
