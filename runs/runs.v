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
pub const err_read_only = 151217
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

// RecordedResult is an owned deep copy of a persisted step result that outlives its RunSession.
// Call destroy() idempotently under -gc none.
pub struct RecordedResult {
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
mut:
	initialized bool
}

// view returns a borrowed RecordedResultView valid while r remains alive.
pub fn (r &RecordedResult) view() RecordedResultView {
	if !r.initialized {
		return RecordedResultView{}
	}
	return RecordedResultView{
		step_seq:        r.step_seq
		idempotency_key: r.idempotency_key
		kind:            r.kind
		status:          r.status
		request_digest:  r.request_digest
		payload:         r.payload
		error_code:      r.error_code
		provenance:      r.provenance
		tokens_used:     r.tokens_used
		effects_used:    r.effects_used
		recorded_at_ns:  r.recorded_at_ns
	}
}

// destroy releases all heap memory owned by RecordedResult idempotently under -gc none.
pub fn (mut r RecordedResult) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	free_str(r.idempotency_key)
	free_str(r.provenance.source_id)
	free_str(r.provenance.tenant_id)
	free_bytes(r.payload)
	r = RecordedResult{}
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
mut:
	status         StepStatus
	request_digest inspect.Digest
	payload        []u8
	error_code     int
	provenance     ai.ProvenanceTag
	tokens_used    u64
	effects_used   u64
	recorded_at_ns u64
}

// RunSession manages a single durable run backed by storage.journal and state.ReceiptLedger.
pub struct RunSession {
mut:
	initialized  bool
	closed       bool
	read_only    bool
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

const run_record_magic = [u8(`A`), `I`, `R`, `N`]!
const run_record_version = u16(1)
const run_rec_header = u8(1)
const run_rec_step = u8(2)
const hex_chars = '0123456789abcdef'

fn clone_str(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn clone_bytes(src []u8) []u8 {
	if src.len == 0 {
		return []u8{}
	}
	mut out := []u8{len: src.len, cap: src.len}
	for i in 0 .. src.len {
		out[i] = src[i]
	}
	return out
}

fn free_bytes(b []u8) {
	if b.cap > 0 {
		unsafe { b.free() }
	}
}

fn append_u16_le(mut buf []u8, v u16) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
}

fn append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
}

fn append_u64_le(mut buf []u8, v u64) {
	for i in 0 .. 8 {
		buf << u8((v >> u64(i * 8)) & 0xff)
	}
}

fn append_str_lp(mut buf []u8, s string) {
	append_u32_le(mut buf, u32(s.len))
	for b in s {
		buf << b
	}
}

fn append_bytes_lp(mut buf []u8, data []u8) {
	append_u32_le(mut buf, u32(data.len))
	for b in data {
		buf << b
	}
}

fn append_digest(mut buf []u8, d inspect.Digest) {
	if d.is_valid() {
		buf << u8(1)
		raw := d.bytes()
		for i in 0 .. 32 {
			buf << raw[i]
		}
	} else {
		buf << u8(0)
	}
}

fn read_u16_le(buf []u8, pos int) !(u16, int) {
	if pos < 0 || buf.len - pos < 2 {
		return errors.new_literal(err_corrupt_journal, .corrupt, 'unexpected EOF reading u16')
	}
	v := u16(buf[pos]) | (u16(buf[pos + 1]) << 8)
	return v, pos + 2
}

fn read_u32_le(buf []u8, pos int) !(u32, int) {
	if pos < 0 || buf.len - pos < 4 {
		return errors.new_literal(err_corrupt_journal, .corrupt, 'unexpected EOF reading u32')
	}
	v := u32(buf[pos]) | (u32(buf[pos + 1]) << 8) | (u32(buf[pos + 2]) << 16) | (u32(buf[pos + 3]) << 24)
	return v, pos + 4
}

fn read_u64_le(buf []u8, pos int) !(u64, int) {
	if pos < 0 || buf.len - pos < 8 {
		return errors.new_literal(err_corrupt_journal, .corrupt, 'unexpected EOF reading u64')
	}
	mut v := u64(0)
	for i in 0 .. 8 {
		v |= u64(buf[pos + i]) << u64(i * 8)
	}
	return v, pos + 8
}

fn read_str_lp(buf []u8, pos int) !(string, int) {
	n, p1 := read_u32_le(buf, pos)!
	if p1 > buf.len || u64(n) > u64(buf.len - p1) {
		return errors.new_literal(err_corrupt_journal, .corrupt, 'corrupt string length in journal')
	}
	if n == 0 {
		return '', p1
	}
	mut out := []u8{len: int(n), cap: int(n)}
	for i in 0 .. int(n) {
		out[i] = buf[p1 + i]
	}
	s := out.bytestr()
	unsafe {
		out.free()
	}
	return s, p1 + int(n)
}

fn read_bytes_lp(buf []u8, pos int) !([]u8, int) {
	n, p1 := read_u32_le(buf, pos)!
	if p1 > buf.len || u64(n) > u64(buf.len - p1) {
		return errors.new_literal(err_corrupt_journal, .corrupt, 'corrupt byte length in journal')
	}
	if n == 0 {
		return []u8{}, p1
	}
	mut out := []u8{len: int(n), cap: int(n)}
	for i in 0 .. int(n) {
		out[i] = buf[p1 + i]
	}
	return out, p1 + int(n)
}

fn read_digest(buf []u8, pos int) !(inspect.Digest, int) {
	if pos < 0 || buf.len - pos < 1 {
		return errors.new_literal(err_corrupt_journal, .corrupt, 'unexpected EOF reading digest flag')
	}
	flag := buf[pos]
	p1 := pos + 1
	if flag == 0 {
		return inspect.Digest{}, p1
	}
	if flag != 1 || buf.len - p1 < 32 {
		return errors.new_literal(err_corrupt_journal, .corrupt, 'corrupt digest in journal')
	}
	mut hex_buf := unsafe { malloc(65) }
	for i in 0 .. 32 {
		b := buf[p1 + i]
		unsafe {
			hex_buf[i * 2] = hex_chars[(b >> 4) & 0x0f]
			hex_buf[i * 2 + 1] = hex_chars[b & 0x0f]
		}
	}
	unsafe {
		hex_buf[64] = 0
	}
	d := inspect.digest_from_hex(unsafe { tos(hex_buf, 64) }) or {
		unsafe { free(hex_buf) }
		errors.destroy_error(err)
		return errors.new_literal(err_corrupt_journal, .corrupt, 'invalid digest hex in journal')
	}
	unsafe { free(hex_buf) }
	return d, p1 + 32
}

fn encode_run_header(run_id RunId) []u8 {
	mut buf := []u8{cap: 16 + run_id.tenant_id.len + run_id.id.len}
	for b in run_record_magic {
		buf << b
	}
	append_u16_le(mut buf, run_record_version)
	buf << run_rec_header
	append_str_lp(mut buf, run_id.tenant_id)
	append_str_lp(mut buf, run_id.id)
	return buf
}

fn encode_step_record(st StoredStep) []u8 {
	mut buf := []u8{cap: 128 + st.idempotency_key.len + st.provenance.source_id.len + st.provenance.tenant_id.len + st.payload.len}
	for b in run_record_magic {
		buf << b
	}
	append_u16_le(mut buf, run_record_version)
	buf << run_rec_step
	append_str_lp(mut buf, st.idempotency_key)
	buf << u8(st.kind)
	buf << u8(st.status)
	append_digest(mut buf, st.request_digest)
	append_u64_le(mut buf, u64(i64(st.error_code)))
	append_u64_le(mut buf, st.tokens_used)
	append_u64_le(mut buf, st.effects_used)
	append_u64_le(mut buf, st.recorded_at_ns)
	buf << u8(st.provenance.origin)
	buf << u8(st.provenance.data_class)
	append_str_lp(mut buf, st.provenance.source_id)
	append_str_lp(mut buf, st.provenance.tenant_id)
	append_digest(mut buf, st.provenance.content_digest)
	append_bytes_lp(mut buf, st.payload)
	return buf
}

fn to_receipt_status(s StepStatus) state.ReceiptStatus {
	return match s {
		.succeeded { .succeeded }
		.failed { .failed_permanent }
		.uncertain { .uncertain }
		.replayed { .succeeded }
		.unset { .unset }
	}
}

fn map_journal_err(err IError) IError {
	code := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	if code == journal.err_read_only {
		return errors.new_literal(err_read_only, .invalid_input, 'run session is read-only')
	}
	if code == journal.err_corrupt_record {
		return errors.new_literal(err_corrupt_journal, .corrupt, 'corrupt journal record')
	}
	if code == journal.err_limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'journal limit exceeded')
	}
	if code == journal.err_canceled {
		return errors.new_literal(err_canceled, .canceled, 'journal operation canceled')
	}
	if code == journal.err_deadline_exceeded {
		return errors.new_literal(err_deadline_exceeded, .timeout, 'journal deadline exceeded')
	}
	if cat == .not_found {
		return errors.new_literal(err_not_found, .not_found, 'run journal not found')
	}
	return errors.new_literal(err_io_failed, .unavailable, 'journal I/O failed')
}

fn free_stored_step(st StoredStep) {
	free_str(st.idempotency_key)
	free_str(st.provenance.source_id)
	free_str(st.provenance.tenant_id)
	free_bytes(st.payload)
}

fn digests_match_optional(a inspect.Digest, b inspect.Digest) bool {
	if !a.is_valid() && !b.is_valid() {
		return true
	}
	if !a.is_valid() || !b.is_valid() {
		return false
	}
	return a.equal(b)
}

fn (mut s RunSession) append_stored_step(st StoredStep) {
	if s.steps.len < s.steps.cap {
		s.steps << st
		return
	}
	new_cap := if s.steps.cap == 0 { 16 } else { s.steps.cap * 2 }
	mut next := []StoredStep{len: s.steps.len + 1, cap: new_cap}
	for i in 0 .. s.steps.len {
		next[i] = s.steps[i]
	}
	next[s.steps.len] = st
	unsafe {
		if s.steps.cap > 0 {
			s.steps.free()
		}
	}
	s.steps = next
}

// validate verifies non-empty safe tenant_id and id on RunId.
pub fn (r RunId) validate() ! {
	if !ai.is_safe_id(r.tenant_id) || !ai.is_safe_id(r.id) {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid RunId tenant_id or id')
	}
}

// validate verifies StepInput fields, non-unset enums, and provenance.
pub fn (s StepInput) validate() ! {
	if !ai.is_safe_id(s.idempotency_key) || s.kind == .unset || s.status == .unset {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid StepInput key, kind, or status')
	}
	s.provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid StepInput provenance')
	}
}

// is_valid reports whether RunCheckpoint is initialized with a valid state digest.
pub fn (c RunCheckpoint) is_valid() bool {
	return c.initialized && c.state_digest.is_valid()
}

// validate checks RunStoreConfig journal settings, step/payload caps, budgets, and clock.
pub fn (c RunStoreConfig) validate() ! {
	if c.journal_path == '' || c.max_steps <= 0 || c.max_payload_bytes <= 0 || !c.clock.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid RunStoreConfig')
	}
	c.journal_cfg.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid journal_cfg')
	}
	c.receipt_cfg.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid receipt_cfg')
	}
	if c.receipt_cfg.max_id_bytes < 128 || c.receipt_cfg.max_entries < c.max_steps
		|| c.receipt_cfg.max_payload_bytes < c.max_payload_bytes {
		return errors.new_literal(err_invalid_config, .invalid_input, 'receipt_cfg limits incompatible with RunStoreConfig')
	}
	c.global_token_budget.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid global_token_budget')
	}
	c.global_effect_budget.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid global_effect_budget')
	}
}

fn replay_journal_records(ctx &bctx.Context, run_id RunId, max_steps int, max_payload_bytes int, mut jrn journal.Journal, mut ledger state.ReceiptLedger, mut token_quota resources.Quota, mut effect_quota resources.Quota, mut steps []StoredStep) !bool {
	cur_val := jrn.replay_from(1) or { return map_journal_err(err) }
	mut cur := unsafe { &journal.ReplayCursor(malloc(int(sizeof(journal.ReplayCursor)))) }
	unsafe {
		*cur = cur_val
	}
	mut saw_header := false
	for {
		rec_val, has_more := cur.next(ctx, mut jrn) or {
			cur.destroy()
			unsafe { free(cur) }
			return map_journal_err(err)
		}
		if !has_more {
			break
		}
		mut rec := unsafe { &journal.Record(malloc(int(sizeof(journal.Record)))) }
		unsafe {
			*rec = rec_val
		}
		if rec.kind() == .snapshot_marker {
			rec.destroy()
			unsafe { free(rec) }
			continue
		}
		rec_seq := rec.seq()
		data := rec.payload_view()
		if data.len < 7 || data[0] != run_record_magic[0] || data[1] != run_record_magic[1]
			|| data[2] != run_record_magic[2] || data[3] != run_record_magic[3] {
			rec.destroy()
			unsafe { free(rec) }
			cur.destroy()
			unsafe { free(cur) }
			return errors.new_literal(err_corrupt_journal, .corrupt, 'invalid run record magic')
		}
		mut pos := 4
		ver, p_ver := read_u16_le(data, pos) or {
			rec.destroy()
			unsafe { free(rec) }
			cur.destroy()
			unsafe { free(cur) }
			return err
		}
		pos = p_ver
		if ver != run_record_version {
			rec.destroy()
			unsafe { free(rec) }
			cur.destroy()
			unsafe { free(cur) }
			return errors.new_literal(err_corrupt_journal, .corrupt, 'unsupported run record version')
		}
		rec_type := data[pos]
		pos++
		if rec_type == run_rec_header {
			if saw_header {
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'duplicate run header record')
			}
			t_id, p_tid := read_str_lp(data, pos) or {
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_tid
			r_id, p_rid := read_str_lp(data, pos) or {
				free_str(t_id)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_rid
			if pos != data.len {
				free_str(t_id)
				free_str(r_id)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'trailing bytes in run header')
			}
			if t_id != run_id.tenant_id || r_id != run_id.id {
				free_str(t_id)
				free_str(r_id)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_tenant_mismatch, .conflict, 'run_id or tenant_id mismatch in journal')
			}
			free_str(t_id)
			free_str(r_id)
			saw_header = true
			rec.destroy()
			unsafe { free(rec) }
		} else if rec_type == run_rec_step {
			if !saw_header {
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'step record before run header')
			}
			key, p_key := read_str_lp(data, pos) or {
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_key
			if data.len - pos < 2 {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'truncated step kind/status')
			}
			kind_val := data[pos]
			status_val := data[pos + 1]
			pos += 2
			if kind_val > u8(StepKind.final_output) || status_val > u8(StepStatus.replayed)
				|| kind_val == 0 || status_val == 0 {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'invalid step kind or status')
			}
			req_dig, p_rd := read_digest(data, pos) or {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_rd
			err_code_u, p_ec := read_u64_le(data, pos) or {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_ec
			tok_used, p_tu := read_u64_le(data, pos) or {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_tu
			eff_used, p_eu := read_u64_le(data, pos) or {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_eu
			rec_ns, p_rn := read_u64_le(data, pos) or {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_rn
			if data.len - pos < 2 {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'truncated provenance enums')
			}
			prov_origin := data[pos]
			prov_class := data[pos + 1]
			pos += 2
			if prov_origin > u8(ai.TrustOrigin.synthetic_simulation)
				|| prov_class > u8(ai.DataClass.secret) || prov_origin == 0 || prov_class == 0 {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'invalid provenance enum in journal')
			}
			prov_src, p_ps := read_str_lp(data, pos) or {
				free_str(key)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_ps
			prov_ten, p_pt := read_str_lp(data, pos) or {
				free_str(key)
				free_str(prov_src)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_pt
			prov_dig, p_pd := read_digest(data, pos) or {
				free_str(key)
				free_str(prov_src)
				free_str(prov_ten)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_pd
			payload, p_pl := read_bytes_lp(data, pos) or {
				free_str(key)
				free_str(prov_src)
				free_str(prov_ten)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return err
			}
			pos = p_pl
			if pos != data.len {
				free_str(key)
				free_str(prov_src)
				free_str(prov_ten)
				free_bytes(payload)
				rec.destroy()
				unsafe { free(rec) }
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'trailing bytes in step record')
			}
			rec.destroy()
			unsafe { free(rec) }

			if !ai.is_safe_id(key) || !ai.is_safe_id(prov_src) || !ai.is_safe_id(prov_ten) {
				free_str(key)
				free_str(prov_src)
				free_str(prov_ten)
				free_bytes(payload)
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_corrupt_journal, .corrupt, 'invalid identifier in step record')
			}
			if prov_ten != run_id.tenant_id {
				free_str(key)
				free_str(prov_src)
				free_str(prov_ten)
				free_bytes(payload)
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_tenant_mismatch, .conflict, 'step provenance tenant_id mismatch during replay')
			}
			if payload.len > max_payload_bytes {
				free_str(key)
				free_str(prov_src)
				free_str(prov_ten)
				free_bytes(payload)
				cur.destroy()
				unsafe { free(cur) }
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'step payload exceeds max_payload_bytes during replay')
			}

			step_kind := unsafe { StepKind(kind_val) }
			step_status := unsafe { StepStatus(status_val) }
			err_code := int(i64(err_code_u))
			mut existing_idx := -1
			for i in 0 .. steps.len {
				if steps[i].idempotency_key == key {
					existing_idx = i
					break
				}
			}
			if existing_idx >= 0 {
				ex := steps[existing_idx]
				if ex.status == .uncertain
					&& (step_status == .succeeded || step_status == .failed)
					&& ex.kind == step_kind
					&& digests_match_optional(ex.request_digest, req_dig)
					&& ex.tokens_used == tok_used && ex.effects_used == eff_used
					&& ex.provenance.origin == unsafe { ai.TrustOrigin(prov_origin) }
					&& ex.provenance.data_class == unsafe { ai.DataClass(prov_class) }
					&& ex.provenance.source_id == prov_src
					&& ex.provenance.tenant_id == prov_ten
					&& digests_match_optional(ex.provenance.content_digest, prov_dig) {
					ledger.reconcile(key, to_receipt_status(step_status), 1, err_code, payload) or {
						free_str(key)
						free_str(prov_src)
						free_str(prov_ten)
						free_bytes(payload)
						errors.destroy_error(err)
						cur.destroy()
						unsafe { free(cur) }
						return errors.new_literal(err_corrupt_journal, .corrupt, 'ledger reconcile failed during replay')
					}
					free_bytes(steps[existing_idx].payload)
					steps[existing_idx].payload = payload
					steps[existing_idx].status = step_status
					steps[existing_idx].error_code = err_code
					steps[existing_idx].recorded_at_ns = rec_ns
					free_str(key)
					free_str(prov_src)
					free_str(prov_ten)
				} else {
					free_str(key)
					free_str(prov_src)
					free_str(prov_ten)
					free_bytes(payload)
					cur.destroy()
					unsafe { free(cur) }
					return errors.new_literal(err_corrupt_journal, .corrupt, 'invalid duplicate step record during replay')
				}
			} else {
				if steps.len >= max_steps {
					free_str(key)
					free_str(prov_src)
					free_str(prov_ten)
					free_bytes(payload)
					cur.destroy()
					unsafe { free(cur) }
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'step count exceeds max_steps during replay')
				}
				if tok_used > 0 {
					tok_ok := token_quota.try_acquire(tok_used) or {
						free_str(key)
						free_str(prov_src)
						free_str(prov_ten)
						free_bytes(payload)
						errors.destroy_error(err)
						cur.destroy()
						unsafe { free(cur) }
						return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token budget exceeded during replay')
					}
					if !tok_ok {
						free_str(key)
						free_str(prov_src)
						free_str(prov_ten)
						free_bytes(payload)
						cur.destroy()
						unsafe { free(cur) }
						return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token budget exceeded during replay')
					}
				}
				if eff_used > 0 {
					eff_ok := effect_quota.try_acquire(eff_used) or {
						free_str(key)
						free_str(prov_src)
						free_str(prov_ten)
						free_bytes(payload)
						errors.destroy_error(err)
						cur.destroy()
						unsafe { free(cur) }
						return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'effect budget exceeded during replay')
					}
					if !eff_ok {
						free_str(key)
						free_str(prov_src)
						free_str(prov_ten)
						free_bytes(payload)
						cur.destroy()
						unsafe { free(cur) }
						return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'effect budget exceeded during replay')
					}
				}
				ledger.record(state.ReceiptSpec{
					idempotency_key: key
					effect_id:       u64(steps.len + 1)
					attempt:         1
					status:          to_receipt_status(step_status)
					error_code:      err_code
					result_payload:  payload
				}) or {
					free_str(key)
					free_str(prov_src)
					free_str(prov_ten)
					free_bytes(payload)
					errors.destroy_error(err)
					cur.destroy()
					unsafe { free(cur) }
					return errors.new_literal(err_corrupt_journal, .corrupt, 'ledger record failed during replay')
				}
				st := StoredStep{
					step_seq:        rec_seq
					idempotency_key: key
					kind:            step_kind
					status:          step_status
					request_digest:  req_dig
					payload:         payload
					error_code:      err_code
					provenance:      ai.ProvenanceTag{
						origin:         unsafe { ai.TrustOrigin(prov_origin) }
						data_class:     unsafe { ai.DataClass(prov_class) }
						source_id:      prov_src
						tenant_id:      prov_ten
						content_digest: prov_dig
					}
					tokens_used:     tok_used
					effects_used:    eff_used
					recorded_at_ns:  rec_ns
				}
				if steps.len < steps.cap {
					steps << st
				} else {
					new_cap := steps.cap * 2
					mut next := []StoredStep{len: steps.len + 1, cap: new_cap}
					for i in 0 .. steps.len {
						next[i] = steps[i]
					}
					next[steps.len] = st
					unsafe {
						steps.free()
					}
					steps = unsafe { next }
				}
			}
		} else {
			rec.destroy()
			unsafe { free(rec) }
			cur.destroy()
			unsafe { free(cur) }
			return errors.new_literal(err_corrupt_journal, .corrupt, 'unknown run record type')
		}
	}
	cur.destroy()
	unsafe { free(cur) }
	return saw_header
}

fn open_or_resume_run(ctx &bctx.Context, run_id RunId, cfg RunStoreConfig, require_existing bool, read_only bool) !RunSession {
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	run_id.validate()!
	cfg.validate()!
	if read_only && cfg.journal_cfg.recovery != .strict_fail {
		return errors.new_literal(err_invalid_config, .invalid_input, 'open_run_readonly requires RecoveryMode.strict_fail')
	}
	jrn_val := if read_only {
		journal.open_file_readonly(cfg.journal_path, cfg.journal_cfg) or {
			return map_journal_err(err)
		}
	} else {
		journal.open_file(cfg.journal_path, cfg.journal_cfg) or { return map_journal_err(err) }
	}
	mut jrn := unsafe { &journal.Journal(malloc(int(sizeof(journal.Journal)))) }
	unsafe {
		*jrn = jrn_val
	}
	ledger_val := state.new_receipt_ledger(cfg.receipt_cfg) or {
		jrn.destroy()
		unsafe { free(jrn) }
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize receipt ledger')
	}
	mut ledger := unsafe { &state.ReceiptLedger(malloc(int(sizeof(state.ReceiptLedger)))) }
	unsafe {
		*ledger = ledger_val
	}
	tok_val := resources.new_quota(cfg.global_token_budget) or {
		jrn.destroy()
		unsafe { free(jrn) }
		ledger.destroy()
		unsafe { free(ledger) }
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize token quota')
	}
	mut token_quota := unsafe { &resources.Quota(malloc(int(sizeof(resources.Quota)))) }
	unsafe {
		*token_quota = tok_val
	}
	eff_val := resources.new_quota(cfg.global_effect_budget) or {
		jrn.destroy()
		unsafe { free(jrn) }
		ledger.destroy()
		unsafe { free(ledger) }
		unsafe { free(token_quota) }
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize effect quota')
	}
	mut effect_quota := unsafe { &resources.Quota(malloc(int(sizeof(resources.Quota)))) }
	unsafe {
		*effect_quota = eff_val
	}
	mut steps := []StoredStep{cap: 16}

	saw_header := replay_journal_records(ctx, run_id, cfg.max_steps, cfg.max_payload_bytes, mut
		*jrn, mut *ledger, mut *token_quota, mut *effect_quota, mut steps) or {
		jrn.destroy()
		unsafe { free(jrn) }
		ledger.destroy()
		unsafe { free(ledger) }
		unsafe { free(token_quota) }
		unsafe { free(effect_quota) }
		for st in steps {
			free_stored_step(st)
		}
		unsafe {
			if steps.cap > 0 {
				steps.free()
			}
		}
		return err
	}

	if !saw_header {
		if require_existing {
			jrn.destroy()
			unsafe { free(jrn) }
			ledger.destroy()
			unsafe { free(ledger) }
			unsafe { free(token_quota) }
			unsafe { free(effect_quota) }
			for st in steps {
				free_stored_step(st)
			}
			unsafe {
				if steps.cap > 0 {
					steps.free()
				}
			}
			return errors.new_literal(err_not_found, .not_found, 'cannot resume empty or uninitialized run journal')
		}
		hdr_bytes := encode_run_header(run_id)
		_ = jrn.append(hdr_bytes) or {
			free_bytes(hdr_bytes)
			jrn.destroy()
			unsafe { free(jrn) }
			ledger.destroy()
			unsafe { free(ledger) }
			unsafe { free(token_quota) }
			unsafe { free(effect_quota) }
			for st in steps {
				free_stored_step(st)
			}
			unsafe {
				if steps.cap > 0 {
					steps.free()
				}
			}
			return map_journal_err(err)
		}
		free_bytes(hdr_bytes)
	}

	owned_cfg := RunStoreConfig{
		...cfg
		journal_path: clone_str(cfg.journal_path)
	}
	jrn_out := unsafe { *jrn }
	ledger_out := unsafe { *ledger }
	tok_out := unsafe { *token_quota }
	eff_out := unsafe { *effect_quota }
	unsafe {
		free(jrn)
		free(ledger)
		free(token_quota)
		free(effect_quota)
	}
	return RunSession{
		initialized:  true
		closed:       false
		read_only:    read_only
		run_id:       RunId{
			tenant_id: clone_str(run_id.tenant_id)
			id:        clone_str(run_id.id)
		}
		cfg:          owned_cfg
		jrn:          jrn_out
		ledger:       ledger_out
		token_quota:  tok_out
		effect_quota: eff_out
		steps:        steps
	}
}

// open_run creates or opens a durable RunSession for run_id backed by storage.journal.
pub fn open_run(ctx &bctx.Context, run_id RunId, cfg RunStoreConfig) !RunSession {
	return open_or_resume_run(ctx, run_id, cfg, false, false)
}

// resume_run reopens an existing durable RunSession, recovering recorded steps and budgets without re-executing effects.
pub fn resume_run(ctx &bctx.Context, run_id RunId, cfg RunStoreConfig) !RunSession {
	return open_or_resume_run(ctx, run_id, cfg, true, false)
}

// open_run_readonly opens an existing durable RunSession in read-only replay mode backed by
// journal.open_file_readonly. Requires cfg.journal_cfg.recovery == .strict_fail (rejecting
// .truncate_corrupt_tail with err_invalid_config so corrupt tails are never silently discarded).
// Never writes headers, truncates, or holds the OS file descriptor open. All mutating operations
// (reserve_step, finalize_step, reconcile_step, record_step, checkpoint) fail closed with
// err_read_only.
pub fn open_run_readonly(ctx &bctx.Context, run_id RunId, cfg RunStoreConfig) !RunSession {
	return open_or_resume_run(ctx, run_id, cfg, true, true)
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
	if !s.is_valid() || idempotency_key == '' {
		return none
	}
	for st in s.steps {
		if st.idempotency_key == idempotency_key {
			return RecordedResultView{
				step_seq:        st.step_seq
				idempotency_key: st.idempotency_key
				kind:            st.kind
				status:          st.status
				request_digest:  st.request_digest
				payload:         st.payload
				error_code:      st.error_code
				provenance:      st.provenance
				tokens_used:     st.tokens_used
				effects_used:    st.effects_used
				recorded_at_ns:  st.recorded_at_ns
			}
		}
	}
	return none
}

// lookup_recorded_owned returns an owned deep copy of a recorded step result if idempotency_key
// was already recorded. The returned RecordedResult does not borrow from s; call destroy() idempotently.
pub fn (s &RunSession) lookup_recorded_owned(idempotency_key string) ?RecordedResult {
	if !s.is_valid() || idempotency_key == '' {
		return none
	}
	for st in s.steps {
		if st.idempotency_key == idempotency_key {
			return RecordedResult{
				step_seq:        st.step_seq
				idempotency_key: clone_str(st.idempotency_key)
				kind:            st.kind
				status:          st.status
				request_digest:  st.request_digest
				payload:         clone_bytes(st.payload)
				error_code:      st.error_code
				provenance:      ai.ProvenanceTag{
					origin:         st.provenance.origin
					data_class:     st.provenance.data_class
					source_id:      clone_str(st.provenance.source_id)
					tenant_id:      clone_str(st.provenance.tenant_id)
					content_digest: st.provenance.content_digest
				}
				tokens_used:     st.tokens_used
				effects_used:    st.effects_used
				recorded_at_ns:  st.recorded_at_ns
				initialized:     true
			}
		}
	}
	return none
}

fn (s &RunSession) check_open() ! {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'run session is uninitialized')
	}
	if s.closed {
		return errors.new_literal(err_closed, .closed, 'run session is closed')
	}
}

fn (s &RunSession) check_writable() ! {
	s.check_open()!
	if s.read_only {
		return errors.new_literal(err_read_only, .invalid_input, 'run session is read-only')
	}
}

fn (mut s RunSession) acquire_budgets(tokens_used u64, effects_used u64) ! {
	if tokens_used > 0 {
		tok_ok := s.token_quota.try_acquire(tokens_used) or {
			errors.destroy_error(err)
			return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'global token budget exceeded')
		}
		if !tok_ok {
			return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'global token budget exceeded')
		}
	}
	if effects_used > 0 {
		eff_ok := s.effect_quota.try_acquire(effects_used) or {
			if tokens_used > 0 {
				s.token_quota.release(tokens_used) or { errors.destroy_error(err) }
			}
			errors.destroy_error(err)
			return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'global effect budget exceeded')
		}
		if !eff_ok {
			if tokens_used > 0 {
				s.token_quota.release(tokens_used) or { errors.destroy_error(err) }
			}
			return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'global effect budget exceeded')
		}
	}
}

fn (mut s RunSession) release_budgets(tokens_used u64, effects_used u64) {
	if tokens_used > 0 {
		s.token_quota.release(tokens_used) or { errors.destroy_error(err) }
	}
	if effects_used > 0 {
		s.effect_quota.release(effects_used) or { errors.destroy_error(err) }
	}
}

// reserve_step durably persists an .uncertain reservation BEFORE external side-effect dispatch.
pub fn (mut s RunSession) reserve_step(ctx &bctx.Context, idempotency_key string, kind StepKind, request_digest inspect.Digest, provenance ai.ProvenanceTag, tokens_used u64, effects_used u64) !u64 {
	s.check_writable()!
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if !ai.is_safe_id(idempotency_key) || kind == .unset {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid reserve_step arguments')
	}
	provenance.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid provenance on reserve_step')
	}
	if provenance.tenant_id != s.run_id.tenant_id {
		return errors.new_literal(err_tenant_mismatch, .conflict, 'step provenance tenant_id mismatch')
	}
	if idempotency_key.len > s.cfg.receipt_cfg.max_id_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'idempotency_key exceeds receipt max_id_bytes')
	}
	for st in s.steps {
		if st.idempotency_key == idempotency_key {
			if st.status == .uncertain {
				return errors.new_literal(err_uncertain_step, .conflict, 'step already reserved as uncertain')
			}
			return errors.new_literal(err_duplicate_step, .conflict, 'duplicate idempotency_key')
		}
	}
	if s.ledger.contains(idempotency_key) {
		return errors.new_literal(err_duplicate_step, .conflict, 'duplicate idempotency_key in receipt ledger')
	}
	if s.steps.len >= s.cfg.max_steps || s.ledger.len() >= s.cfg.receipt_cfg.max_entries {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_steps or receipt capacity exceeded')
	}
	s.acquire_budgets(tokens_used, effects_used)!
	ts_ns := s.cfg.clock.now_mono_ns() or {
		s.release_budgets(tokens_used, effects_used)
		errors.destroy_error(err)
		return errors.new_literal(err_io_failed, .unavailable, 'clock read failed')
	}
	st := StoredStep{
		step_seq:        0
		idempotency_key: clone_str(idempotency_key)
		kind:            kind
		status:          .uncertain
		request_digest:  request_digest
		payload:         []u8{}
		error_code:      0
		provenance:      ai.ProvenanceTag{
			origin:         provenance.origin
			data_class:     provenance.data_class
			source_id:      clone_str(provenance.source_id)
			tenant_id:      clone_str(provenance.tenant_id)
			content_digest: provenance.content_digest
		}
		tokens_used:     tokens_used
		effects_used:    effects_used
		recorded_at_ns:  ts_ns
	}
	rec_bytes := encode_step_record(st)
	defer {
		free_bytes(rec_bytes)
	}
	meta := s.jrn.append(rec_bytes) or {
		free_stored_step(st)
		s.release_budgets(tokens_used, effects_used)
		return map_journal_err(err)
	}
	s.jrn.sync() or {
		free_stored_step(st)
		s.release_budgets(tokens_used, effects_used)
		return map_journal_err(err)
	}
	s.ledger.record(state.ReceiptSpec{
		idempotency_key: idempotency_key
		effect_id:       u64(s.steps.len + 1)
		attempt:         1
		status:          .uncertain
		error_code:      0
		result_payload:  []u8{}
	}) or {
		free_stored_step(st)
		s.release_budgets(tokens_used, effects_used)
		errors.destroy_error(err)
		return errors.new_literal(err_duplicate_step, .conflict, 'receipt ledger record failed')
	}
	s.append_stored_step(StoredStep{
		step_seq:        meta.seq
		idempotency_key: st.idempotency_key
		kind:            st.kind
		status:          st.status
		request_digest:  st.request_digest
		payload:         st.payload
		error_code:      st.error_code
		provenance:      st.provenance
		tokens_used:     st.tokens_used
		effects_used:    st.effects_used
		recorded_at_ns:  st.recorded_at_ns
	})
	return meta.seq
}

fn (mut s RunSession) resolve_uncertain_step(ctx &bctx.Context, idempotency_key string, status StepStatus, payload []u8, error_code int) ! {
	s.check_writable()!
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if !ai.is_safe_id(idempotency_key) || (status != .succeeded && status != .failed) {
		return errors.new_literal(err_invalid_input, .invalid_input, 'resolve requires terminal succeeded or failed status')
	}
	if idempotency_key.len > s.cfg.receipt_cfg.max_id_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'idempotency_key exceeds receipt max_id_bytes')
	}
	if payload.len > s.cfg.max_payload_bytes || payload.len > s.cfg.receipt_cfg.max_payload_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'step payload exceeds max_payload_bytes')
	}
	mut idx := -1
	for i in 0 .. s.steps.len {
		if s.steps[i].idempotency_key == idempotency_key {
			idx = i
			break
		}
	}
	if idx < 0 {
		return errors.new_literal(err_not_found, .not_found, 'step idempotency_key not found')
	}
	if s.steps[idx].status != .uncertain {
		return errors.new_literal(err_duplicate_step, .conflict, 'step is already terminal')
	}
	ts_ns := s.cfg.clock.now_mono_ns() or {
		errors.destroy_error(err)
		return errors.new_literal(err_io_failed, .unavailable, 'clock read failed')
	}
	owned_payload := clone_bytes(payload)
	mut ok := false
	defer {
		if !ok {
			free_bytes(owned_payload)
		}
	}
	updated := StoredStep{
		step_seq:        s.steps[idx].step_seq
		idempotency_key: s.steps[idx].idempotency_key
		kind:            s.steps[idx].kind
		status:          status
		request_digest:  s.steps[idx].request_digest
		payload:         owned_payload
		error_code:      error_code
		provenance:      s.steps[idx].provenance
		tokens_used:     s.steps[idx].tokens_used
		effects_used:    s.steps[idx].effects_used
		recorded_at_ns:  ts_ns
	}
	rec_bytes := encode_step_record(updated)
	defer {
		free_bytes(rec_bytes)
	}
	_ = s.jrn.append(rec_bytes) or { return map_journal_err(err) }
	s.ledger.reconcile(idempotency_key, to_receipt_status(status), 1, error_code, owned_payload) or {
		errors.destroy_error(err)
		return errors.new_literal(err_duplicate_step, .conflict, 'receipt reconcile failed')
	}
	free_bytes(s.steps[idx].payload)
	s.steps[idx].payload = owned_payload
	s.steps[idx].status = status
	s.steps[idx].error_code = error_code
	s.steps[idx].recorded_at_ns = ts_ns
	ok = true
}

// finalize_step transitions a previously reserved .uncertain step to terminal .succeeded or .failed.
pub fn (mut s RunSession) finalize_step(ctx &bctx.Context, idempotency_key string, status StepStatus, payload []u8, error_code int) ! {
	s.resolve_uncertain_step(ctx, idempotency_key, status, payload, error_code)!
}

// reconcile_step resolves a recovered .uncertain step after external verification without automatic redispatch.
pub fn (mut s RunSession) reconcile_step(ctx &bctx.Context, idempotency_key string, status StepStatus, payload []u8, error_code int) ! {
	s.resolve_uncertain_step(ctx, idempotency_key, status, payload, error_code)!
}

// record_step enforces global budgets, deduplicates by idempotency_key, and appends to journal.
pub fn (mut s RunSession) record_step(ctx &bctx.Context, input StepInput) !u64 {
	s.check_writable()!
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	input.validate()!
	if input.provenance.tenant_id != s.run_id.tenant_id {
		return errors.new_literal(err_tenant_mismatch, .conflict, 'step provenance tenant_id mismatch')
	}
	if input.idempotency_key.len > s.cfg.receipt_cfg.max_id_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'idempotency_key exceeds receipt max_id_bytes')
	}
	for st in s.steps {
		if st.idempotency_key == input.idempotency_key {
			if st.status == .uncertain {
				return errors.new_literal(err_uncertain_step, .conflict, 'uncertain step must be reconciled, not re-recorded')
			}
			return errors.new_literal(err_duplicate_step, .conflict, 'duplicate idempotency_key')
		}
	}
	if s.ledger.contains(input.idempotency_key) {
		return errors.new_literal(err_duplicate_step, .conflict, 'duplicate idempotency_key in receipt ledger')
	}
	if s.steps.len >= s.cfg.max_steps || s.ledger.len() >= s.cfg.receipt_cfg.max_entries
		|| input.payload.len > s.cfg.max_payload_bytes
		|| input.payload.len > s.cfg.receipt_cfg.max_payload_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'step count or payload limit exceeded')
	}
	s.acquire_budgets(input.tokens_used, input.effects_used)!
	ts_ns := s.cfg.clock.now_mono_ns() or {
		s.release_budgets(input.tokens_used, input.effects_used)
		errors.destroy_error(err)
		return errors.new_literal(err_io_failed, .unavailable, 'clock read failed')
	}
	st := StoredStep{
		step_seq:        0
		idempotency_key: clone_str(input.idempotency_key)
		kind:            input.kind
		status:          input.status
		request_digest:  input.request_digest
		payload:         clone_bytes(input.payload)
		error_code:      input.error_code
		provenance:      ai.ProvenanceTag{
			origin:         input.provenance.origin
			data_class:     input.provenance.data_class
			source_id:      clone_str(input.provenance.source_id)
			tenant_id:      clone_str(input.provenance.tenant_id)
			content_digest: input.provenance.content_digest
		}
		tokens_used:     input.tokens_used
		effects_used:    input.effects_used
		recorded_at_ns:  ts_ns
	}
	rec_bytes := encode_step_record(st)
	defer {
		free_bytes(rec_bytes)
	}
	meta := s.jrn.append(rec_bytes) or {
		free_stored_step(st)
		s.release_budgets(input.tokens_used, input.effects_used)
		return map_journal_err(err)
	}
	s.ledger.record(state.ReceiptSpec{
		idempotency_key: input.idempotency_key
		effect_id:       u64(s.steps.len + 1)
		attempt:         1
		status:          to_receipt_status(input.status)
		error_code:      input.error_code
		result_payload:  input.payload
	}) or {
		free_stored_step(st)
		s.release_budgets(input.tokens_used, input.effects_used)
		errors.destroy_error(err)
		return errors.new_literal(err_duplicate_step, .conflict, 'receipt ledger record failed')
	}
	s.append_stored_step(StoredStep{
		step_seq:        meta.seq
		idempotency_key: st.idempotency_key
		kind:            st.kind
		status:          st.status
		request_digest:  st.request_digest
		payload:         st.payload
		error_code:      st.error_code
		provenance:      st.provenance
		tokens_used:     st.tokens_used
		effects_used:    st.effects_used
		recorded_at_ns:  st.recorded_at_ns
	})
	return meta.seq
}

// checkpoint persists a durable snapshot marker and returns the current RunCheckpoint.
pub fn (mut s RunSession) checkpoint(ctx &bctx.Context) !RunCheckpoint {
	s.check_writable()!
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	mut buf := []u8{cap: 64 + s.steps.len * 32}
	defer {
		free_bytes(buf)
	}
	append_str_lp(mut buf, s.run_id.tenant_id)
	append_str_lp(mut buf, s.run_id.id)
	append_u32_le(mut buf, u32(s.steps.len))
	for st in s.steps {
		append_u64_le(mut buf, st.step_seq)
		append_str_lp(mut buf, st.idempotency_key)
		buf << u8(st.kind)
		buf << u8(st.status)
		append_u64_le(mut buf, st.tokens_used)
		append_u64_le(mut buf, st.effects_used)
	}
	state_digest := ai.digest_bytes(buf)
	mut snap := s.jrn.snapshot(buf) or { return map_journal_err(err) }
	snap.destroy()
	last_seq := if s.steps.len > 0 { s.steps[s.steps.len - 1].step_seq } else { u64(0) }
	return RunCheckpoint{
		run_id:        s.run_id
		last_seq:      last_seq
		total_tokens:  s.token_quota.used()
		total_effects: s.effect_quota.used()
		state_digest:  state_digest
		initialized:   true
	}
}

// close flushes and closes the underlying journal cleanly.
pub fn (mut s RunSession) close() ! {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'run session is uninitialized')
	}
	if s.closed {
		return
	}
	s.closed = true
	s.jrn.close() or { return map_journal_err(err) }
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
	for st in s.steps {
		free_stored_step(st)
	}
	unsafe {
		if s.steps.cap > 0 {
			s.steps.free()
		}
	}
	s.steps = []StoredStep{}
	free_str(s.run_id.tenant_id)
	free_str(s.run_id.id)
	free_str(s.cfg.journal_path)
	s.run_id = RunId{}
	s.cfg = RunStoreConfig{}
}
