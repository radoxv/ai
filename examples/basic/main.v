module main

import ai
import ai.eval
import ai.models
import ai.tokenizer
import base.errors
import codec.json

fn run() ! {
	artifact := 'demo-weights-v1'.bytes()
	defer {
		unsafe { artifact.free() }
	}
	digest := ai.digest_bytes(artifact)
	tok_digest := ai.digest_str('demo-vocab-v1')

	manifest := models.Manifest{
		model_id:            'demo-linear'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     digest
		artifact_size_bytes: u64(artifact.len)
		tokenizer_id:        'demo-vocab'
		tokenizer_digest:    tok_digest
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'MIT'
			class:                  .permissive_oss
			origin_url:             'https://example.invalid/models/demo-linear'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		max_context_tokens:  128
	}
	allowed_lic := [models.LicenseClass.permissive_oss]
	defer {
		unsafe { allowed_lic.free() }
	}
	allowed_quant := [ai.QuantizationKind.fp64]
	defer {
		unsafe { allowed_quant.free() }
	}
	policy := models.ModelPolicy{
		allowed_licenses:      allowed_lic
		allowed_quantizations: allowed_quant
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    65536
		expected_tokenizer_id: 'demo-vocab'
	}
	mut reg := models.new_registry(models.RegistryConfig{
		max_models: 8
	})!
	defer {
		reg.destroy()
	}
	mut mref := reg.admit(manifest, artifact, policy)!
	defer {
		mref.destroy()
	}
	assert mref.is_valid()

	vocab := ['hello', ' ', 'world']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	specials := []tokenizer.SpecialTokenSpec{}
	mut tok := tokenizer.new_tokenizer(tokenizer.TokenizerConfig{
		vocab_version:          '1.0.0'
		corpus_id:              'demo'
		offset_unit:            .bytes
		unknown_policy:         .byte_fallback
		max_input_bytes:        1024
		max_output_tokens:      256
		allow_special_in_input: false
	}, vocab, specials)!
	defer {
		tok.destroy()
	}
	mut offsets := tok.encode_with_offsets('hello world')!
	defer {
		offsets.destroy()
	}
	assert offsets.len() == 3

	mut hex_buf := []u8{len: 71, cap: 71}
	defer {
		unsafe { hex_buf.free() }
	}
	n := ai.format_sha256_prefixed_into(digest, mut hex_buf)!
	digest_str := hex_buf[..n].bytestr()
	defer {
		unsafe { digest_str.free() }
	}
	jlimits := json.JsonLimits{
		max_bytes:        8192
		max_depth:        8
		max_tokens:       256
		max_string_bytes: 512
		max_members:      64
	}
	mut gen_cfg := eval.build_generation_config_json(.fp64, 0.0, 64, jlimits)!
	defer {
		unsafe { gen_cfg.free() }
	}
	lineage := eval.RiskweirLineage{
		model_id:               'demo-linear'
		model_digest:           digest_str
		prompt_id:              'prompt-v1'
		prompt_digest:          digest_str
		dataset_id:             'holdout-v1'
		dataset_digest:         digest_str
		split:                  'holdout'
		runner_id:              'ai-eval'
		runner_version:         ai.version
		scorer_id:              'exact-oracle'
		scorer_digest:          digest_str
		generation_config_json: gen_cfg
	}
	attest := eval.RiskweirAttestation{
		status:           .attested_iid
		attested_by:      'ci-harness'
		sampling_plan_id: 'plan-v1'
	}
	trials := [
		eval.RiskweirTrial{
			attempt_id:      'att-001'
			unit_id:         'unit-001'
			seed:            eval.int_seed(42)
			outcome:         .pass_zero
			recorded_at_utc: '2026-12-12T00:00:00Z'
		},
	]
	defer {
		unsafe { trials.free() }
	}
	mut jsonl := eval.export_riskweir_neutral_jsonl(trials, lineage, attest, jlimits)!
	defer {
		unsafe { jsonl.free() }
	}
	assert jsonl.len > 0
}

fn main() {
	run() or {
		errors.destroy_error(err)
		exit(1)
	}
}
