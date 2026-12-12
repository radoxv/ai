# Module Specification — `ai.runs`

- **Catalog surface:** `ai.runs` (P1)
- **Layer:** 1 (`runs/`)
- **Error range:** `151200..151299`
- **Runtime imports:** `ai`, `base.context as bctx`, `base.errors`, `base.resources`, `codec`, `inspect`, `memory`, `observe`, `security.primitives`, `state`, `storage.journal`, `storage.pages`

## Responsibilities

Durable run lifecycle, append-only CRC32C-framed step journaling via
`storage.journal.Journal`, idempotent side-effect deduplication via
`state.ReceiptLedger`, global token/effect budgeting, and crash-safe replay.

## Public API

- Honest boundary predicates: `promises_identical_model_regeneration() == false`, `replays_external_side_effects() == false`
- `RunId` (`validate() !` — tenant-scoped run identity)
- `StepKind`, `StepStatus`, `StepInput` (`validate() !`)
- `RecordedResultView` (preserves `request_digest` and `provenance`)
- `RunCheckpoint` (`is_valid`)
- `RunStoreConfig` (`validate() !`; embeds explicit `state.ReceiptLedgerConfig`)
- `RunSession` (`open_run`, `resume_run`, `run_id`, `lookup_recorded`, `reserve_step`, `finalize_step`, `reconcile_step`, `record_step`, `checkpoint`, `step_count`, `tokens_used`, `effects_used`, `close`, `destroy`)

## Invariants & Ownership

- **Replay never repeats side effects:** `lookup_recorded(idempotency_key)` returns previously persisted step payloads after `resume_run` so callers reuse recorded tool/model outcomes instead of re-invoking external actions.
- **No identical LLM regeneration claim:** replay restores recorded outputs verbatim and never promises that re-running a stochastic model would regenerate identical tokens.
- Global token and effect budgets are enforced monotonically across live steps and recovered on `resume_run`.
- `RunSession` owns its `storage.journal.Journal`, `state.ReceiptLedger`, and `base.resources.Budget`; call `close()` then `destroy()`.
