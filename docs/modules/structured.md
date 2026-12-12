# Module Specification — `ai.structured`

- **Catalog surface:** `ai.structured` (P1)
- **Layer:** 1 (`structured/`)
- **Error range:** `150600..150699`
- **Runtime imports:** `ai`, `base.errors`, `base.validate`, `codec.json`, `codec.schema`, `inspect`, `security.primitives`

## Responsibilities

Bounded finite grammar compilation from `codec.schema.Schema` or explicit enum
choice lists, incremental constrained decoding masks, and final structured JSON
validation separating structural syntax/schema violations from semantic domain
violations.

## Public API

- Honest boundary predicate: `syntactic_validity_implies_semantic_truth() == false`
- `GrammarKind`, `GrammarLimits` (`validate() !`), `Grammar` (`is_valid`, `digest`, `destroy`)
- `compile_schema(s &schema.Schema, limits GrammarLimits) !Grammar`
- `compile_choices(choices []string, limits GrammarLimits) !Grammar`
- `ConstrainedDecoder` (`new_constrained_decoder`, `allowed_next_mask_into`, `advance`, `is_complete`, `finalize`, `destroy`)
- `SemanticValidatorFn = fn (doc &json.JsonDocument, mut report validate.Report, user_data voidptr) !`
- `ValidationReport` (`is_syntactically_valid`, `is_semantically_valid`, `is_fully_valid`, `structural_count`, `semantic_count`, `destroy`)
- `validate_structured_json(raw []u8, s &schema.Schema, unknown json.UnknownFieldPolicy, limits json.JsonLimits, max_violations int, sem ?SemanticValidatorFn, user_data voidptr) !ValidationReport`

## Invariants & Ownership

- Rejects unbounded or oversized schemas exceeding `GrammarLimits` with explicit diagnostics.
- Invalid JSON or schema mismatches are always rejected; `ValidationReport` keeps structural violations strictly distinct from semantic violations so callers never mistake syntactic conformity for factual truth.
- `Grammar`, `ConstrainedDecoder`, and `ValidationReport` expose idempotent `destroy()`.
