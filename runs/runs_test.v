module runs

import ai
import base.context as bctx
import base.errors
import base.resources
import codec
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
