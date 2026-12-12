# Module Specification — `ai.skills`

- **Catalog surface:** `ai.skills` (P2)
- **Layer:** 3 (`skills/`)
- **Error range:** `151600..151699`
- **Runtime imports:** `ai`, `ai.guard`, `ai.toolcall`, `base.errors`, `codec.schema`, `security.capabilities`

## Responsibilities

Declarative catalog of AI skills, verifiable capability/tool/data-class
preconditions, and compatibility reporting with zero direct OS or physical
resource access and mandatory external approval disclosure.

## Public API

- Honest boundary predicates: `has_direct_resource_access() == false`, `requires_external_approval() == true`
- `RequirementKind` (`.unset`, `.capability_right`, `.tool_registered`, `.max_data_class`, `.offline_only`, `.approval_required`)
- `Requirement` (`validate() !`), `SkillSpec` (`validate() !`), `SkillSpecView`
- `SkillReport` (`is_compatible`, `missing_count`, `missing_at`, `denial_reason`, `destroy`)
- `CatalogConfig` (`validate() !`), `SkillCatalog` (`new_catalog`, `register`, `describe`, `check_compatibility`, `len`, `destroy`)

## Invariants & Ownership

- Duplicate skill names or invalid requirements fail closed without mutating catalog state.
- `check_compatibility` evaluates every declared `Requirement` fail-closed and lists all missing preconditions explicitly without executing any side effect.
- `SkillCatalog` and `SkillReport` expose idempotent `destroy()`.
