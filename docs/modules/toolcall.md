# Module Specification — `ai.toolcall`

- **Catalog surface:** `ai.tools` (P1; renamed `toolcall` to avoid colliding with repository `tools/`)
- **Layer:** 2 (`toolcall/`)
- **Error range:** `151100..151199`
- **Runtime imports:** `ai`, `ai.guard`, `base.context as bctx`, `base.errors`, `codec.json`, `codec.schema`, `inspect`, `observe`, `security`, `security.capabilities`

## Responsibilities

Typed, schema-validated, capability- and approval-gated tool invocation without
ambient authority or generic shell string execution.

## Public API

- Honest boundary predicate: `allows_raw_shell_strings() == false`
- `ToolHandlerFn = fn (self voidptr, mut ctx bctx.Context, args &json.JsonDocument, mut dst []u8) !int`
- `ToolSpec` (`validate() !` — binds typed `args_schema`, `result_schema`, `effect_kind`, `required_right`, `requires_approval`, byte limits, and handler)
- `ToolRequest` (`validate() !` — carries untrusted JSON arguments, principal, destination, provenance, and estimated cost)
- `ToolReceipt` (`is_valid`, `result_view`, `destroy`)
- `ToolRegistryConfig` (`validate() !`), `ToolRegistry` (`new_registry`, `register`, `contains`, `requires_approval`, `effect_kind_of`, `required_right_of`, `len`, `call(mut ctx bctx.Context, req ToolRequest, mut g guard.Guard, mut cap_reg capabilities.CapabilityRegistry, cap_tok capabilities.CapabilityToken, approval ?guard.ApprovalToken) !ToolReceipt`, `destroy`)

## Invariants & Ownership

- Rejects tool specs naming raw shells (`sh`, `bash`, `cmd`, `powershell`, `exec_shell`) or declaring unconstrained shell-command fields.
- Validates JSON arguments against `args_schema` (strict `.reject` duplicate keys and unknown fields) **before** authorizing or executing the handler.
- Authorizes every call through `ai.guard.Guard` + `security.capabilities.CapabilityToken` (and `guard.ApprovalToken` when required); rejected calls never invoke the handler.
- Validates handler output against `result_schema` and always wraps returned bytes as `ai.UntrustedBytes` with `.tool_output` provenance.
