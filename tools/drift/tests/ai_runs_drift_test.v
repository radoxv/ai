module main

import ai
import ai.runs
import base.context as bctx
import base.errors
import base.resources
import codec
import drift_v
import observe
import os
import state
import storage.journal
import storage.pages
import x.json2

fn drift_run_cfg(jpath string, tok_limit u64, eff_limit u64) !runs.RunStoreConfig {
	clk := observe.system_clock_ref(.system_utc)!
	return runs.RunStoreConfig{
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

fn step_status_str(s runs.StepStatus) string {
	return match s {
		.succeeded { 'succeeded' }
		.failed { 'failed' }
		.uncertain { 'uncertain' }
		.replayed { 'replayed' }
		.unset { 'unset' }
	}
}

fn run_ai_runs_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut status := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	observed_writes := []string{}

	jpath := '.build/ai_runs_drift_${case_id}_${os.getpid()}.jrnl'
	defer {
		if os.exists(jpath) {
			os.rm(jpath) or { errors.destroy_error(err) }
		}
		unsafe { jpath.free() }
	}

	bctx_bg := bctx.background()
	prov := ai.ProvenanceTag{
		origin:     .tool_output
		data_class: .internal
		source_id:  'tool-1'
		tenant_id:  'tenant-a'
	}
	req_dig := ai.digest_str('req-1')

	match op {
		'runs_zero_config' {
			if _ := (runs.RunStoreConfig{}).validate() {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'runs_boundary_flags' {
			bool_out = runs.promises_identical_model_regeneration()
			bool_sec = runs.replays_external_side_effects()
		}
		'runs_record_and_resume' {
			cfg := drift_run_cfg(jpath, 100, 5)!
			rid := runs.RunId{
				tenant_id: 'tenant-a'
				id:        'run-1'
			}
			mut sess := runs.open_run(&bctx_bg, rid, cfg)!
			p1 := 'tool-result-v1'.bytes()
			p2 := 'final-v1'.bytes()
			defer {
				unsafe {
					p1.free()
					p2.free()
				}
			}
			_ = sess.record_step(&bctx_bg, runs.StepInput{
				idempotency_key: 'step-1'
				kind:            .tool_call
				status:          .succeeded
				request_digest:  req_dig
				payload:         p1
				provenance:      prov
				tokens_used:     25
				effects_used:    1
			})!
			_ = sess.record_step(&bctx_bg, runs.StepInput{
				idempotency_key: 'step-2'
				kind:            .final_output
				status:          .succeeded
				request_digest:  req_dig
				payload:         p2
				provenance:      prov
				tokens_used:     25
				effects_used:    0
			})!
			sess.close() or {}
			sess.destroy()

			mut resumed := runs.resume_run(&bctx_bg, rid, cfg)!
			defer {
				resumed.close() or {}
				resumed.destroy()
			}
			int_out = i64(resumed.step_count())
			rec := resumed.lookup_recorded('step-1') or { return error('missing step-1') }
			text_out = rec.payload.bytestr()
			bool_out = resumed.tokens_used() == 50 && resumed.effects_used() == 1
		}
		'runs_duplicate_key' {
			cfg := drift_run_cfg(jpath, 100, 5)!
			rid := runs.RunId{
				tenant_id: 'tenant-a'
				id:        'run-dup'
			}
			mut sess := runs.open_run(&bctx_bg, rid, cfg)!
			defer {
				sess.close() or {}
				sess.destroy()
			}
			p1 := 'ok'.bytes()
			defer {
				unsafe { p1.free() }
			}
			_ = sess.record_step(&bctx_bg, runs.StepInput{
				idempotency_key: 'step-1'
				kind:            .tool_call
				status:          .succeeded
				request_digest:  req_dig
				payload:         p1
				provenance:      prov
				tokens_used:     10
				effects_used:    1
			})!
			if _ := sess.record_step(&bctx_bg, runs.StepInput{
				idempotency_key: 'step-1'
				kind:            .tool_call
				status:          .succeeded
				request_digest:  req_dig
				payload:         p1
				provenance:      prov
				tokens_used:     10
				effects_used:    1
			}) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(sess.step_count())
		}
		'runs_budget_exceeded' {
			cfg := drift_run_cfg(jpath, 50, 5)!
			rid := runs.RunId{
				tenant_id: 'tenant-a'
				id:        'run-budget'
			}
			mut sess := runs.open_run(&bctx_bg, rid, cfg)!
			defer {
				sess.close() or {}
				sess.destroy()
			}
			p1 := 'ok'.bytes()
			defer {
				unsafe { p1.free() }
			}
			_ = sess.record_step(&bctx_bg, runs.StepInput{
				idempotency_key: 'step-1'
				kind:            .tool_call
				status:          .succeeded
				request_digest:  req_dig
				payload:         p1
				provenance:      prov
				tokens_used:     30
				effects_used:    1
			})!
			if _ := sess.record_step(&bctx_bg, runs.StepInput{
				idempotency_key: 'step-2'
				kind:            .tool_call
				status:          .succeeded
				request_digest:  req_dig
				payload:         p1
				provenance:      prov
				tokens_used:     30
				effects_used:    1
			}) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(sess.step_count())
		}
		'runs_tenant_mismatch' {
			cfg := drift_run_cfg(jpath, 100, 5)!
			rid1 := runs.RunId{
				tenant_id: 'tenant-a'
				id:        'run-1'
			}
			mut sess := runs.open_run(&bctx_bg, rid1, cfg)!
			sess.close() or {}
			sess.destroy()

			rid2 := runs.RunId{
				tenant_id: 'tenant-b'
				id:        'run-1'
			}
			if _ := runs.resume_run(&bctx_bg, rid2, cfg) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'runs_uncertain_recovery' {
			cfg := drift_run_cfg(jpath, 100, 5)!
			rid := runs.RunId{
				tenant_id: 'tenant-a'
				id:        'run-unc'
			}
			mut sess := runs.open_run(&bctx_bg, rid, cfg)!
			_ = sess.reserve_step(&bctx_bg, 'step-u', .tool_call, req_dig, prov, 10, 1)!
			sess.close() or {}
			sess.destroy()

			mut resumed := runs.resume_run(&bctx_bg, rid, cfg)!
			defer {
				resumed.close() or {}
				resumed.destroy()
			}
			rec := resumed.lookup_recorded('step-u') or { return error('missing step-u') }
			status = step_status_str(rec.status).clone()
			if _ := resumed.reserve_step(&bctx_bg, 'step-u', .tool_call, req_dig, prov, 10, 1) {
				bool_out = false
			} else {
				bool_out = errors.code_of(err) == runs.err_uncertain_step
				errors.destroy_error(err)
			}
		}
		'runs_open_readonly', 'runs_lookup_owned_detached' {
			cfg := drift_run_cfg(jpath, 100, 5)!
			rid := runs.RunId{
				tenant_id: 'tenant-a'
				id:        'run-drift'
			}
			readonly := op == 'runs_open_readonly'
			key := if readonly { 'step-ro' } else { 'step-owned' }
			payload := if readonly { 'tool-ro-v1'.bytes() } else { 'detached-payload-v1'.bytes() }
			defer {
				unsafe { payload.free() }
			}
			input := runs.StepInput{
				idempotency_key: key
				kind:            .tool_call
				status:          .succeeded
				request_digest:  req_dig
				payload:         payload
				provenance:      prov
				tokens_used:     1
				effects_used:    1
			}
			mut sess := runs.open_run(&bctx_bg, rid, cfg)!
			defer {
				sess.destroy()
			}
			_ = sess.record_step(&bctx_bg, input)!
			if readonly {
				sess.close()!
				mut reader := runs.open_run_readonly(&bctx_bg, rid, cfg)!
				defer {
					reader.destroy()
				}
				rec := reader.lookup_recorded(key) or { return error('missing recorded step-ro') }
				int_out = i64(reader.step_count())
				text_out = rec.payload.bytestr()

				mut reserve_code := 0
				mut checkpoint_code := 0
				if _ := reader.record_step(&bctx_bg, runs.StepInput{
					...input
					idempotency_key: 'step-blocked-record'
				}) {
				} else {
					int_sec = i64(errors.code_of(err))
					errors.destroy_error(err)
				}
				if _ := reader.reserve_step(&bctx_bg, 'step-blocked-reserve', .tool_call,
					req_dig, prov, 1, 1) {
				} else {
					reserve_code = errors.code_of(err)
					errors.destroy_error(err)
				}
				if _ := reader.checkpoint(&bctx_bg) {
				} else {
					checkpoint_code = errors.code_of(err)
					errors.destroy_error(err)
				}
				bool_out = int_sec == runs.err_read_only && reserve_code == runs.err_read_only
					&& checkpoint_code == runs.err_read_only
			} else {
				mut owned := sess.lookup_recorded_owned(key) or {
					return error('missing owned step-owned')
				}
				sess.destroy()
				view := owned.view()
				text_out = view.payload.bytestr()
				bool_out = view.idempotency_key == key
				owned.destroy()
				owned.destroy()
				cleared := owned.view()
				bool_sec = cleared.idempotency_key == '' && cleared.payload.len == 0
			}
		}
		'runs_open_readonly_rejects' {
			cfg := drift_run_cfg(jpath, 100, 5)!
			rid := runs.RunId{
				tenant_id: 'tenant-a'
				id:        'run-ro-reject'
			}
			mut missing_code := 0
			if mut missing := runs.open_run_readonly(&bctx_bg, rid, cfg) {
				missing.destroy()
			} else {
				missing_code = errors.code_of(err)
				errors.destroy_error(err)
			}

			mut writer := runs.open_run(&bctx_bg, rid, cfg)!
			defer {
				writer.destroy()
			}
			writer.close()!
			trunc_cfg := runs.RunStoreConfig{
				...cfg
				journal_cfg: journal.JournalConfig{
					...cfg.journal_cfg
					recovery: .truncate_corrupt_tail
				}
			}
			mut trunc_code := 0
			if mut reader := runs.open_run_readonly(&bctx_bg, rid, trunc_cfg) {
				reader.destroy()
			} else {
				ok = false
				trunc_code = errors.code_of(err)
				err_code = '${trunc_code}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			text_out = 'missing=${missing_code}|truncate=${trunc_code}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['status'] = json2.Any(status)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			obs_map.free()
			if err_code != '' {
				err_code.free()
			}
			if status != '' {
				status.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ai_runs_contract() ! {
	cases := [
		'zero-config-fails-closed',
		'boundary-flags-no-identical-regen-or-effect-replay',
		'record-and-resume-replays-recorded-payload-verbatim',
		'duplicate-idempotency-key-rejected-atomically',
		'global-token-budget-exceeded-rejected',
		'cross-tenant-resume-fails-closed',
		'reserved-uncertain-step-blocks-auto-redispatch-until-reconciled',
		'open-run-readonly-replays-and-blocks-mutations',
		'open-run-readonly-rejects-missing-and-non-strict-recovery',
		'lookup-recorded-owned-survives-session-destroy',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-runs'
		test:     'tools.drift.tests.ai_runs_drift_test#test_ai_runs_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_runs_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
