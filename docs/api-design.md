# API Design Standard — `radoxv/ai`

`radoxv/ai` adheres strictly to **V6 Design Standard 0.2**:

## 1. Core Conventions

- **Native first:** uses V `[]T`, `string`, `?T`, `!T`, `IError`, and lower-layer
  `radoxv/*` types directly without creating wrapper frameworks or duplicating
  errors, contexts, budgets, codecs, indices, capabilities, sandboxes, journals,
  tensors, or autodiff primitives.
- **Canonical naming:** English `snake_case` functions/fields, `PascalCase`
  types, `new_<type>` / `open_<kind>` constructors, `destroy()` for idempotent
  `-gc none` teardown, `validate() !` on every `*Config`, `*Policy`, `*Spec`,
  `*Options`, `*Manifest`, `*Lineage`, and `*Envelope` struct, and
  `is_valid() bool` for diagnostic-free checks.
- **No `pub: valid` / `pub: initialized` input fields:** callers never supply
  validity booleans; every input is validated explicitly via `validate() !` or
  `is_valid() bool`.
- **Fail-closed enums:** every policy, mode, kind, origin, data class, stop
  reason, license class, eviction policy, verdict, and status enum puts `.unset`
  first (`0`) so zero values fail closed.
- **`*_into` convention:** caller-provided destination buffers use canonical
  name `mut dst` in `(inputs..., mut dst, policy/limits...)` order (with
  `mut dst` directly after the receiver on `copy_into`) and verify capacity
  before mutating any element (error atomicity).
- **Context alias:** `import base.context as bctx`; cancellable or deadline-aware
  operations take `ctx &bctx.Context` (non-blocking checks) or
  `mut ctx bctx.Context` (blocking / callback registration) as the first
  parameter after the receiver. Pure functions take no context.
- **Callback vtables (`*Ref`):** provider/adapter vtables (`InferenceProviderRef`,
  `TokenGeneratorRef`, `EmbedderRef`, `RerankerRef`, `ScorerRef`,
  `TrainerProviderRef`, `PlannerRef`, `VlaProviderRef`, `WorldModelProviderRef`)
  place `self voidptr` first; standalone user callbacks (`SemanticValidatorFn`)
  place `user_data voidptr` last.
- **Disjoint error code block (`150000..154999`):** each of the 22 modules owns
  an exclusive 100-code sub-block (`150000..152199` allocated in `0.1.0`),
  constructed with `base.errors.new_literal(code, category, '...')`. Callers
  dispatch on numeric codes or `base.errors.category_of(err)`, never message
  strings.

## 2. Public API Review Checklist

- [ ] Every `pub struct`, `pub enum`, `pub type`, `pub const`, and `pub fn` has a concise docstring.
- [ ] Every `*Config`, `*Policy`, `*Spec`, `*Options`, and `*Manifest` exposes `validate() !` and fails closed on zero values / `.unset`.
- [ ] No input struct exposes `pub: valid` or `pub: initialized` bool fields.
- [ ] All `*_into` APIs use canonical `mut dst` and leave `dst` unchanged on error.
- [ ] Ownership, borrowing, invalidation, and concurrency are documented per module.
- [ ] Zero `vlib` or repo-root directory shadowing (`kvcache` avoids `vlib/cache`; `toolcall` avoids repo `tools/`).
- [ ] Honest epistemic predicates declare authority, determinism, and execution boundaries.
- [ ] Behavioural changes are captured in `.drift/contracts/ai-*.toml` and approved by the owner.
