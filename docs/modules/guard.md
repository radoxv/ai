# Module Specification — `ai.guard`

- **Catalog surface:** `ai.guard` (P1)
- **Layer:** 1 (`guard/`)
- **Error range:** `150400..150499`
- **Runtime imports:** `ai`, `base.context as bctx`, `base.errors`, `base.resources`, `codec.json`, `codec.schema`, `inspect`, `observe`, `security`, `security.capabilities`, `security.primitives`, `sync`

## Responsibilities

Out-of-model data/control separation, default-deny egress allowlists, human
approval gates bound to exact action/parameters/destination/expiry, immediate
revocation, resource budget reservation, and redacted hash-chained receipts.

## Public API

- Honest boundary predicates: `is_drift_approval() == false`, `enforces_in_model_alignment() == false`
- `EffectKind`, `TlsMode`, `ApprovalMode`, `EffectRequest` (`validate() !`)
- `EgressRule`, `EgressPolicy` (`validate() !`, `default_deny` must be `true`)
- `ApprovalRequest`, `ApprovalIssuerConfig`, `ApprovalIssuer` (`new_approval_issuer`, `issue`), `ApprovalToken` (`is_valid() bool`, `matches_effect(req EffectRequest) bool`)
- `Permit` (`is_valid() bool`, `permit_id() u64`)
- `Receipt` (`is_valid() bool`)
- `GuardConfig` (`validate() !`; binds `tenant_id` and `security.AuditConfig`)
- `Guard` (`new_guard`, `guard_id`, `register_approval`, `is_approval_eligible`, `authorize`, `verify_and_consume_permit`, `revoke_permit`, `check_destination`, `reserve_tokens`, `reserve_effects`, `validate_tool_result`, `record_receipt`, `verify_audit_log`, `destroy`)

## Invariants & Ownership

- **Data/control separation:** untrusted documents or model outputs can never grant authority; `authorize` always verifies an explicit `security.capabilities.CapabilityToken` against `CapabilityRegistry`.
- **Exact binding & non-replay:** `ApprovalToken` and `Permit` bind to `(principal.subject, principal.tenant_id, action, destination, sha256(params_canonical), expires_at_ns)`. Replaying an already-consumed approval or permit, or mutating any parameter byte, fails closed.
- **Default-deny egress:** destinations not matching an explicit `EgressRule` or exceeding `allowed_max_class` fail closed.
- **Tool responses remain untrusted:** `validate_tool_result` checks JSON syntax and `codec.schema.Schema` and always returns `ai.UntrustedBytes` with `.tool_output` provenance.
- **Thread safety:** `Guard` synchronizes permit, approval, revocation, and audit state under an internal `sync.Mutex`.
- **Lifetime audit ceilings:** `max_permits`, `max_approvals`, and `max_receipts` are lifetime monotonic audit ceilings for a `Guard` instance.
- Operational approvals and receipts are **never** DRIFT approvals or release gates.
