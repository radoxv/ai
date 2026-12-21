module runs

import ai
import base.context as bctx
import base.errors
import base.resources
import codec
import inspect
import observe
import os
import state
import storage.journal
import storage.pages

fn make_run_cfg(jpath string, tok_limit u64, eff_limit u64) !RunStoreConfig {
	clk := observe.system_clock_ref(.system_utc)!
	return RunStoreConfig{
		journal_path:         jpath
		journal_cfg:          journal.JournalConfig{
			durability:       pages.DurabilityMode.buffered_write
			checksum:         codec.ChecksumPolicy.crc32c
			recovery:         journal.RecoveryMode.strict_fail
			max_record_bytes: 4096
			max_total_bytes:  65536
		}
		receipt_cfg:          state.ReceiptLedgerConfig{
			max_entries:       32
			max_id_bytes:      128
			max_payload_bytes: 4096
			capacity_policy:   state.CapacityPolicy.reject_when_full
		}
		max_steps:            32
		max_payload_bytes:    4096
		global_token_budget:  resources.finite_limit(tok_limit)
		global_effect_budget: resources.finite_limit(eff_limit)
		clock:                clk
	}
}

fn test_zero_config_and_boundary_flags() {
	assert !promises_identical_model_regeneration()
	assert !replays_external_side_effects()
	if _ := (RunStoreConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_record_resume_and_budget_enforcement() ! {
	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	jpath := if td.ends_with('/') {
		'${td}ai_runs_test_resume_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_runs_test_resume_${os.getpid()}.jrnl'
	}
	defer {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
		unsafe { jpath.free() }
	}

	ctx := bctx.background()
	cfg := make_run_cfg(jpath, 100, 5)!
	rid := RunId{
		tenant_id: 'tenant-a'
		id:        'run-1'
	}
	prov := ai.ProvenanceTag{
		origin:     .tool_output
		data_class: .internal
		source_id:  'tool-1'
		tenant_id:  'tenant-a'
	}
	req_dig := ai.digest_str('req-1')

	mut sess := open_run(&ctx, rid, cfg)!
	payload := 'tool-result-v1'.bytes()
	defer {
		unsafe { payload.free() }
	}
	_ = sess.record_step(&ctx, StepInput{
		idempotency_key: 'step-1'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         payload
		provenance:      prov
		tokens_used:     60
		effects_used:    1
	})!

	// Duplicate idempotency_key rejected atomically.
	if _ := sess.record_step(&ctx, StepInput{
		idempotency_key: 'step-1'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         payload
		provenance:      prov
		tokens_used:     10
		effects_used:    1
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_step
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Budget exceeded rejected atomically.
	if _ := sess.record_step(&ctx, StepInput{
		idempotency_key: 'step-2'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         payload
		provenance:      prov
		tokens_used:     50
		effects_used:    1
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_budget_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	cp := sess.checkpoint(&ctx)!
	assert cp.is_valid()
	assert cp.total_tokens == 60
	sess.close() or {}
	sess.destroy()

	// Cross-tenant resume fails closed.
	other_rid := RunId{
		tenant_id: 'tenant-b'
		id:        'run-1'
	}
	if _ := resume_run(&ctx, other_rid, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_tenant_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Same-tenant resume recovers recorded step & budget.
	mut resumed := resume_run(&ctx, rid, cfg)!
	defer {
		resumed.close() or {}
		resumed.destroy()
	}
	assert resumed.step_count() == 1
	assert resumed.tokens_used() == 60
	assert resumed.effects_used() == 1
	rec := resumed.lookup_recorded('step-1') or {
		assert false
		return
	}
	res_str := rec.payload.bytestr()
	assert res_str == 'tool-result-v1'
	unsafe { res_str.free() }
	assert rec.status == .succeeded
}

fn test_reserve_crash_recovery_and_reconcile() ! {
	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	jpath := if td.ends_with('/') {
		'${td}ai_runs_test_uncertain_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_runs_test_uncertain_${os.getpid()}.jrnl'
	}
	defer {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
		unsafe { jpath.free() }
	}

	ctx := bctx.background()
	cfg := make_run_cfg(jpath, 100, 5)!
	rid := RunId{
		tenant_id: 'tenant-a'
		id:        'run-uncertain'
	}
	prov := ai.ProvenanceTag{
		origin:     .tool_output
		data_class: .internal
		source_id:  'tool-1'
		tenant_id:  'tenant-a'
	}
	req_dig := ai.digest_str('req-u')

	mut sess := open_run(&ctx, rid, cfg)!
	_ = sess.reserve_step(&ctx, 'step-u', .tool_call, req_dig, prov, 20, 1)!
	sess.close() or {}
	sess.destroy()

	mut resumed := resume_run(&ctx, rid, cfg)!
	defer {
		resumed.close() or {}
		resumed.destroy()
	}
	rec := resumed.lookup_recorded('step-u') or {
		assert false
		return
	}
	assert rec.status == .uncertain

	// Attempting to re-reserve or record_step on .uncertain fails closed.
	if _ := resumed.reserve_step(&ctx, 'step-u', .tool_call, req_dig, prov, 20, 1) {
		assert false
	} else {
		assert errors.code_of(err) == err_uncertain_step
		errors.destroy_error(err)
	}

	// Reconcile resolves .uncertain -> .succeeded.
	done_payload := 'reconciled-ok'.bytes()
	defer {
		unsafe { done_payload.free() }
	}
	resumed.reconcile_step(&ctx, 'step-u', .succeeded, done_payload, 0)!
	rec2 := resumed.lookup_recorded('step-u') or {
		assert false
		return
	}
	assert rec2.status == .succeeded
	rec2_str := rec2.payload.bytestr()
	assert rec2_str == 'reconciled-ok'
	unsafe { rec2_str.free() }
}

fn test_rejected_record_step_leaves_clean_resume() ! {
	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	jpath := if td.ends_with('/') {
		'${td}ai_runs_test_rejected_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_runs_test_rejected_${os.getpid()}.jrnl'
	}
	defer {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
		unsafe { jpath.free() }
	}

	ctx := bctx.background()
	cfg := make_run_cfg(jpath, 100, 5)!
	rid := RunId{
		tenant_id: 'tenant-a'
		id:        'run-rejected'
	}
	prov := ai.ProvenanceTag{
		origin:     .tool_output
		data_class: .internal
		source_id:  'tool-1'
		tenant_id:  'tenant-a'
	}
	req_dig := ai.digest_str('req-r')

	mut sess := open_run(&ctx, rid, cfg)!
	p1 := 'ok-step'.bytes()
	defer {
		unsafe { p1.free() }
	}
	_ = sess.record_step(&ctx, StepInput{
		idempotency_key: 'step-ok'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         p1
		provenance:      prov
		tokens_used:     25
		effects_used:    1
	})!

	// Attempt rejected record_step (payload > max_payload_bytes).
	mut big_payload := []u8{len: 4097, cap: 4097, init: u8(`a`)}
	defer {
		unsafe { big_payload.free() }
	}
	if _ := sess.record_step(&ctx, StepInput{
		idempotency_key: 'step-too-big'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         big_payload
		provenance:      prov
		tokens_used:     10
		effects_used:    1
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Attempt rejected record_step (idempotency_key > receipt_cfg.max_id_bytes / safe_id limit).
	mut long_key := 'k'.repeat(129)
	defer {
		unsafe { long_key.free() }
	}
	if _ := sess.record_step(&ctx, StepInput{
		idempotency_key: long_key
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         p1
		provenance:      prov
		tokens_used:     10
		effects_used:    1
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}

	sess.close() or {}
	sess.destroy()

	mut resumed := resume_run(&ctx, rid, cfg)!
	defer {
		resumed.close() or {}
		resumed.destroy()
	}
	assert resumed.step_count() == 1
	assert resumed.tokens_used() == 25
	assert resumed.effects_used() == 1
	assert resumed.lookup_recorded('step-ok') != none
	assert resumed.lookup_recorded('step-too-big') == none
}

fn test_replay_enforces_step_payload_limits_and_tenant_isolation() ! {
	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	jpath := if td.ends_with('/') {
		'${td}ai_runs_test_replay_guards_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_runs_test_replay_guards_${os.getpid()}.jrnl'
	}
	jpath_tenant := if td.ends_with('/') {
		'${td}ai_runs_test_replay_tenant_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_runs_test_replay_tenant_${os.getpid()}.jrnl'
	}
	defer {
		for p in [jpath, jpath_tenant] {
			os.rm(p) or {
				msg := err.msg()
				unsafe {
					err.free()
					msg.free()
				}
			}
		}
		unsafe {
			jpath.free()
			jpath_tenant.free()
		}
	}
	if os.exists(jpath) {
		os.rm(jpath) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
	}
	if os.exists(jpath_tenant) {
		os.rm(jpath_tenant) or {
			msg := err.msg()
			unsafe {
				err.free()
				msg.free()
			}
		}
	}

	ctx := bctx.background()
	rid := RunId{
		tenant_id: 'tenant-a'
		id:        'run-limits'
	}
	prov := ai.ProvenanceTag{
		origin:     .tool_output
		data_class: .internal
		source_id:  'tool-1'
		tenant_id:  'tenant-a'
	}
	req_dig := ai.digest_str('req-lim')

	cfg_wide := make_run_cfg(jpath, 100, 10)!
	mut sess := open_run(&ctx, rid, cfg_wide)!
	p1 := '0123456789'.bytes()
	defer {
		unsafe { p1.free() }
	}
	_ = sess.record_step(&ctx, StepInput{
		idempotency_key: 'step-1'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         p1
		provenance:      prov
		tokens_used:     5
		effects_used:    1
	})!
	_ = sess.record_step(&ctx, StepInput{
		idempotency_key: 'step-2'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         p1
		provenance:      prov
		tokens_used:     5
		effects_used:    1
	})!
	sess.close() or {}
	sess.destroy()

	// 1. Resume with max_steps == 1 on a 2-step journal MUST fail closed with err_limit_exceeded.
	cfg_small_steps := RunStoreConfig{
		...cfg_wide
		max_steps: 1
	}
	if mut s_bad := resume_run(&ctx, rid, cfg_small_steps) {
		s_bad.close() or {}
		s_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	// 2. Resume with max_payload_bytes == 4 on a 10-byte step payload MUST fail closed with err_limit_exceeded.
	cfg_small_payload := RunStoreConfig{
		...cfg_wide
		max_payload_bytes: 4
	}
	if mut s_bad2 := resume_run(&ctx, rid, cfg_small_payload) {
		s_bad2.close() or {}
		s_bad2.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}

	// 3. Tampered step record with cross-tenant provenance inside tenant-a journal MUST fail closed.
	cfg_ten := make_run_cfg(jpath_tenant, 100, 10)!
	mut jrn := journal.open_file(jpath_tenant, cfg_ten.journal_cfg)!
	hdr := encode_run_header(rid)
	_ = jrn.append(hdr)!
	free_bytes(hdr)
	bad_step := StoredStep{
		step_seq:        2
		idempotency_key: 'step-cross'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         p1
		error_code:      0
		provenance:      ai.ProvenanceTag{
			origin:     .tool_output
			data_class: .internal
			source_id:  'tool-evil'
			tenant_id:  'tenant-evil'
		}
		tokens_used:     1
		effects_used:    1
		recorded_at_ns:  1
	}
	bad_rec := encode_step_record(bad_step)
	_ = jrn.append(bad_rec)!
	free_bytes(bad_rec)
	jrn.close() or {}
	jrn.destroy()

	if mut s_bad3 := resume_run(&ctx, rid, cfg_ten) {
		s_bad3.close() or {}
		s_bad3.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_tenant_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// 4. Round-trip reserve_step + finalize_step with absent (uninitialized) request_digest MUST resume cleanly.
	jpath_nodig := if td.ends_with('/') {
		'${td}ai_runs_test_nodig_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_runs_test_nodig_${os.getpid()}.jrnl'
	}
	jpath_tamper := if td.ends_with('/') {
		'${td}ai_runs_test_tamper_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_runs_test_tamper_${os.getpid()}.jrnl'
	}
	jpath_badid := if td.ends_with('/') {
		'${td}ai_runs_test_badid_${os.getpid()}.jrnl'
	} else {
		'${td}/ai_runs_test_badid_${os.getpid()}.jrnl'
	}
	defer {
		for p in [jpath_nodig, jpath_tamper, jpath_badid] {
			os.rm(p) or {
				msg := err.msg()
				unsafe {
					err.free()
					msg.free()
				}
			}
		}
		unsafe {
			jpath_nodig.free()
			jpath_tamper.free()
			jpath_badid.free()
		}
	}
	for p in [jpath_nodig, jpath_tamper, jpath_badid] {
		if os.exists(p) {
			os.rm(p) or {
				msg := err.msg()
				unsafe {
					err.free()
					msg.free()
				}
			}
		}
	}

	cfg_nodig := make_run_cfg(jpath_nodig, 100, 10)!
	mut sess_nd := open_run(&ctx, rid, cfg_nodig)!
	_ = sess_nd.reserve_step(&ctx, 'step-nodig', .tool_call, inspect.Digest{}, prov, 7, 1)!
	sess_nd.finalize_step(&ctx, 'step-nodig', .succeeded, p1, 0)!
	sess_nd.close() or {}
	sess_nd.destroy()

	mut res_nd := resume_run(&ctx, rid, cfg_nodig)!
	defer {
		res_nd.close() or {}
		res_nd.destroy()
	}
	nd_rec := res_nd.lookup_recorded('step-nodig') or {
		assert false
		return
	}
	assert nd_rec.status == .succeeded
	assert res_nd.tokens_used() == 7

	// 5. Tampered reconciliation with conflicting tokens_used/digest MUST fail with err_corrupt_journal.
	cfg_tamper := make_run_cfg(jpath_tamper, 100, 10)!
	mut jrn_t := journal.open_file(jpath_tamper, cfg_tamper.journal_cfg)!
	hdr_t := encode_run_header(rid)
	_ = jrn_t.append(hdr_t)!
	free_bytes(hdr_t)
	res_step := StoredStep{
		step_seq:        2
		idempotency_key: 'step-u'
		kind:            .tool_call
		status:          .uncertain
		request_digest:  req_dig
		payload:         []u8{}
		error_code:      0
		provenance:      prov
		tokens_used:     5
		effects_used:    1
		recorded_at_ns:  1
	}
	res_rec := encode_step_record(res_step)
	_ = jrn_t.append(res_rec)!
	free_bytes(res_rec)
	bad_fin := StoredStep{
		step_seq:        3
		idempotency_key: 'step-u'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         p1
		error_code:      0
		provenance:      prov
		tokens_used:     50
		effects_used:    1
		recorded_at_ns:  2
	}
	bad_fin_rec := encode_step_record(bad_fin)
	_ = jrn_t.append(bad_fin_rec)!
	free_bytes(bad_fin_rec)
	jrn_t.close() or {}
	jrn_t.destroy()

	if mut s_bad4 := resume_run(&ctx, rid, cfg_tamper) {
		s_bad4.close() or {}
		s_bad4.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt_journal
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}

	// 6. Unsafe identifier in replayed step record MUST fail with err_corrupt_journal.
	cfg_badid := make_run_cfg(jpath_badid, 100, 10)!
	mut jrn_b := journal.open_file(jpath_badid, cfg_badid.journal_cfg)!
	hdr_b := encode_run_header(rid)
	_ = jrn_b.append(hdr_b)!
	free_bytes(hdr_b)
	bad_id_step := StoredStep{
		step_seq:        2
		idempotency_key: 'bad key\n'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         p1
		error_code:      0
		provenance:      prov
		tokens_used:     1
		effects_used:    1
		recorded_at_ns:  1
	}
	bad_id_rec := encode_step_record(bad_id_step)
	_ = jrn_b.append(bad_id_rec)!
	free_bytes(bad_id_rec)
	jrn_b.close() or {}
	jrn_b.destroy()

	if mut s_bad5 := resume_run(&ctx, rid, cfg_badid) {
		s_bad5.close() or {}
		s_bad5.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt_journal
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}
}

fn test_open_run_readonly_and_lookup_recorded_owned() ! {
	td := os.temp_dir()
	defer {
		unsafe { td.free() }
	}
	pid := os.getpid()
	jpath := '${td}${os.path_separator}ai_runs_test_readonly_${pid}.jrnl'
	missing_path := '${td}${os.path_separator}ai_runs_test_readonly_missing_${pid}.jrnl'
	empty_path := '${td}${os.path_separator}ai_runs_test_readonly_empty_${pid}.jrnl'
	defer {
		unsafe {
			jpath.free()
			missing_path.free()
			empty_path.free()
		}
	}
	for i := 0; i < 3; i++ {
		p := if i == 0 {
			jpath
		} else if i == 1 {
			missing_path
		} else {
			empty_path
		}
		if os.exists(p) {
			os.rm(p) or { errors.destroy_error(err) }
		}
	}
	defer {
		for i := 0; i < 3; i++ {
			p := if i == 0 {
				jpath
			} else if i == 1 {
				missing_path
			} else {
				empty_path
			}
			if os.exists(p) {
				os.rm(p) or { errors.destroy_error(err) }
			}
		}
	}

	ctx := bctx.background()
	rid := RunId{
		tenant_id: 'tenant-ro'
		id:        'run-ro-1'
	}
	cfg_missing := make_run_cfg(missing_path, 100, 10)!
	if mut sm := open_run_readonly(&ctx, rid, cfg_missing) {
		sm.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_not_found
		assert errors.category_of(err) == .not_found
		errors.destroy_error(err)
	}
	assert !os.exists(missing_path)

	mut ef := os.open_file(empty_path, 'wb')!
	ef.close()
	cfg_empty := make_run_cfg(empty_path, 100, 10)!
	if mut se := open_run_readonly(&ctx, rid, cfg_empty) {
		se.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt_journal
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}

	cfg := make_run_cfg(jpath, 100, 10)!
	payload := [u8(`o`), `k`, `!`]
	defer {
		unsafe { payload.free() }
	}
	req_dig := ai.digest_bytes(payload)
	prov := ai.ProvenanceTag{
		origin:         .tool_output
		data_class:     .internal
		source_id:      'tool-ro'
		tenant_id:      rid.tenant_id
		content_digest: req_dig
	}
	mut sw := open_run(&ctx, rid, cfg)!
	_ = sw.record_step(&ctx, StepInput{
		idempotency_key: 'step-ro-1'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         payload
		error_code:      0
		provenance:      prov
		tokens_used:     12
		effects_used:    1
	})!
	sw.close()!
	sw.destroy()

	// open_run_readonly must reject .truncate_corrupt_tail fail-closed (requires .strict_fail).
	trunc_cfg := RunStoreConfig{
		...cfg
		journal_cfg: journal.JournalConfig{
			...cfg.journal_cfg
			recovery: journal.RecoveryMode.truncate_corrupt_tail
		}
	}
	if mut st := open_run_readonly(&ctx, rid, trunc_cfg) {
		st.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	mut sr := open_run_readonly(&ctx, rid, cfg)!
	assert sr.is_valid()
	assert sr.step_count() == 1
	assert sr.tokens_used() == 12
	assert sr.effects_used() == 1

	// All mutations must fail closed with err_read_only.
	if _ := sr.reserve_step(&ctx, 'step-ro-2', .tool_call, req_dig, prov, 1, 1) {
		sr.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_read_only
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := sr.finalize_step(&ctx, 'step-ro-1', .succeeded, payload, 0) {
		sr.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_read_only
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := sr.reconcile_step(&ctx, 'step-ro-1', .failed, payload, 1) {
		sr.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_read_only
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := sr.record_step(&ctx, StepInput{
		idempotency_key: 'step-ro-3'
		kind:            .tool_call
		status:          .succeeded
		request_digest:  req_dig
		payload:         payload
		error_code:      0
		provenance:      prov
		tokens_used:     1
		effects_used:    1
	}) {
		sr.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_read_only
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := sr.checkpoint(&ctx) {
		sr.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_read_only
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	assert sr.lookup_recorded_owned('') == none
	assert sr.lookup_recorded_owned('does-not-exist') == none
	mut owned := sr.lookup_recorded_owned('step-ro-1') or {
		sr.destroy()
		assert false
		return
	}
	// Destroy the session completely before inspecting owned copy (proves deep copy lifetime).
	sr.close()!
	sr.close()!
	sr.destroy()
	sr.destroy()

	assert owned.idempotency_key == 'step-ro-1'
	assert owned.kind == .tool_call
	assert owned.status == .succeeded
	assert owned.payload == payload
	assert owned.provenance.source_id == 'tool-ro'
	assert owned.provenance.tenant_id == 'tenant-ro'
	assert owned.tokens_used == 12
	assert owned.effects_used == 1
	assert owned.request_digest.equal(req_dig)
	v := owned.view()
	assert v.idempotency_key == 'step-ro-1'
	assert v.payload == payload
	owned.destroy()
	owned.destroy()
}
