// Module runs implements durable agent run lifecycle, append-only CRC32C step
// journaling via storage.journal, idempotent side-effect deduplication via
// state.ReceiptLedger, global budgeting, and replay without repeating effects.
module runs

import ai
import base.context as bctx
import base.errors
import base.resources
import inspect
import observe
import state
import storage.journal

// Local stable error codes for module ai.runs (151200..151299).
pub const err_invalid_config = 151201
pub const err_uninitialized = 151202
pub const err_closed = 151203
pub const err_invalid_input = 151204
pub const err_tenant_mismatch = 151205
pub const err_duplicate_step = 151206
pub const err_budget_exceeded = 151207
pub const err_limit_exceeded = 151208
pub const err_corrupt_journal = 151209
pub const err_io_failed = 151210
pub const err_invalid_context = 151211
pub const err_canceled = 151212
pub const err_deadline_exceeded = 151213
pub const err_uncertain_step = 151214
pub const err_request_digest_mismatch = 151215
pub const err_not_found = 151216
pub const err_not_implemented = 151299

// StepKind classifies durable steps recorded in a RunSession journal.
// Zero value .unset fails closed.
pub enum StepKind {
	unset
	model_generation
	tool_call
	approval_gate
	checkpoint
	final_output
}

// StepStatus classifies the observed execution state of a recorded step.
// Zero value .unset fails closed.
pub enum StepStatus {
	unset
	succeeded
	failed
	uncertain
	replayed
}

// RunId uniquely scopes a durable run to a tenant and run identifier.
pub struct RunId {
pub:
	tenant_id string
	id        string
}

// StepInput describes a step to persist durably with its idempotency key, request digest, provenance, and cost.
pub struct StepInput {
pub:
	idempotency_key string
	kind            StepKind
	status          StepStatus
	request_digest  inspect.Digest
	payload         []u8
	error_code      int
	provenance      ai.ProvenanceTag
	tokens_used     u64
	effects_used    u64
}

// RecordedResultView is a borrowed read-only view over a persisted step result preserving provenance and request binding.
pub struct RecordedResultView {
pub:
	step_seq        u64
	idempotency_key string
	kind            StepKind
	status          StepStatus
	request_digest  inspect.Digest
	payload         []u8
	error_code      int
	provenance      ai.ProvenanceTag
	tokens_used     u64
	effects_used    u64
	recorded_at_ns  u64
}

// RunCheckpoint captures durable run progress and a SHA-256 digest of recorded step history.
pub struct RunCheckpoint {
pub:
	run_id        RunId
	last_seq      u64
	total_tokens  u64
	total_effects u64
	state_digest  inspect.Digest
mut:
	initialized bool
}

// RunStoreConfig configures the underlying storage.journal, receipt ledger, budgets, and clock.
pub struct RunStoreConfig {
pub:
	journal_path         string
	journal_cfg          journal.JournalConfig
	receipt_cfg          state.ReceiptLedgerConfig
	max_steps            int
	max_payload_bytes    int
	global_token_budget  resources.Limit
	global_effect_budget resources.Limit
	clock                observe.ClockRef
}

struct StoredStep {
	step_seq        u64
	idempotency_key string
	kind            StepKind
	status          StepStatus
	request_digest  inspect.Digest
	payload         []u8
	error_code      int
	provenance      ai.ProvenanceTag
	tokens_used     u64
	effects_used    u64
	recorded_at_ns  u64
}

// RunSession manages a single durable run backed by storage.journal and state.ReceiptLedger.
pub struct RunSession {
mut:
	initialized  bool
	closed       bool
	run_id       RunId
	cfg          RunStoreConfig
	jrn          journal.Journal
	ledger       state.ReceiptLedger
	token_quota  resources.Quota
	effect_quota resources.Quota
	steps        []StoredStep
}

// promises_identical_model_regeneration reports false: replay returns recorded outputs verbatim.
pub fn promises_identical_model_regeneration() bool {
	return false
}

// replays_external_side_effects reports false: replay deduplicates via idempotency_key and skips re-execution.
pub fn replays_external_side_effects() bool {
	return false
}

// validate verifies non-empty safe tenant_id and id on RunId.
pub fn (r RunId) validate() ! {
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate verifies StepInput fields, non-unset enums, and provenance.
pub fn (s StepInput) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether RunCheckpoint is initialized with a valid state digest.
pub fn (c RunCheckpoint) is_valid() bool {
	return c.initialized && c.state_digest.is_valid()
}

// validate checks RunStoreConfig journal settings, step/payload caps, budgets, and clock.
pub fn (c RunStoreConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// open_run creates or opens a durable RunSession for run_id backed by storage.journal.
pub fn open_run(ctx &bctx.Context, run_id RunId, cfg RunStoreConfig) !RunSession {
	_ = ctx
	_ = run_id
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// resume_run reopens an existing durable RunSession, recovering recorded steps and budgets without re-executing effects.
pub fn resume_run(ctx &bctx.Context, run_id RunId, cfg RunStoreConfig) !RunSession {
	_ = ctx
	_ = run_id
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether RunSession is initialized and open.
pub fn (s &RunSession) is_valid() bool {
	return s.initialized && !s.closed
}

// run_id returns the tenant-scoped RunId owned by RunSession.
pub fn (s &RunSession) run_id() RunId {
	return s.run_id
}

// step_count returns the number of durably recorded steps in RunSession.
pub fn (s &RunSession) step_count() int {
	return s.steps.len
}

// tokens_used returns cumulative tokens consumed across live and recovered steps.
pub fn (s &RunSession) tokens_used() u64 {
	return s.token_quota.used()
}

// effects_used returns cumulative external effects consumed across live and recovered steps.
pub fn (s &RunSession) effects_used() u64 {
	return s.effect_quota.used()
}

// lookup_recorded returns a borrowed RecordedResultView if idempotency_key was already recorded.
pub fn (s &RunSession) lookup_recorded(idempotency_key string) ?RecordedResultView {
	_ = s
	_ = idempotency_key
	return none
}

// reserve_step durably persists an .uncertain reservation BEFORE external side-effect dispatch.
pub fn (mut s RunSession) reserve_step(ctx &bctx.Context, idempotency_key string, kind StepKind, request_digest inspect.Digest, provenance ai.ProvenanceTag, tokens_used u64, effects_used u64) !u64 {
	_ = s
	_ = ctx
	_ = idempotency_key
	_ = kind
	_ = request_digest
	_ = provenance
	_ = tokens_used
	_ = effects_used
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// finalize_step transitions a previously reserved .uncertain step to terminal .succeeded or .failed.
pub fn (mut s RunSession) finalize_step(ctx &bctx.Context, idempotency_key string, status StepStatus, payload []u8, error_code int) ! {
	_ = s
	_ = ctx
	_ = idempotency_key
	_ = status
	_ = payload
	_ = error_code
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// reconcile_step resolves a recovered .uncertain step after external verification without automatic redispatch.
pub fn (mut s RunSession) reconcile_step(ctx &bctx.Context, idempotency_key string, status StepStatus, payload []u8, error_code int) ! {
	_ = s
	_ = ctx
	_ = idempotency_key
	_ = status
	_ = payload
	_ = error_code
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// record_step enforces global budgets, deduplicates by idempotency_key, and appends to journal.
pub fn (mut s RunSession) record_step(ctx &bctx.Context, input StepInput) !u64 {
	_ = s
	_ = ctx
	_ = input
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// checkpoint persists a durable snapshot marker and returns the current RunCheckpoint.
pub fn (mut s RunSession) checkpoint(ctx &bctx.Context) !RunCheckpoint {
	_ = s
	_ = ctx
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// close flushes and closes the underlying journal cleanly.
pub fn (mut s RunSession) close() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases RunSession journal, receipt ledger, and step buffers idempotently under -gc none.
pub fn (mut s RunSession) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	s.closed = true
	s.jrn.destroy()
	s.ledger.destroy()
	s.steps = []StoredStep{}
}
