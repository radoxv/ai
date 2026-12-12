module main

import ai
import ai.retrieval
import base.context as bctx
import base.errors
import codec
import collections.bitset
import collections.hash
import drift_v
import search
import search.analyzer
import search.fulltext
import search.vector
import x.json2

fn drift_retriever_cfg(emb retrieval.EmbedderRef, dim int) retrieval.RetrieverConfig {
	az := analyzer.AnalyzerConfig{
		version:            .v1
		tokenizer:          .ascii_alnum
		normalize:          .nfc
		case_fold:          .ascii_lower
		min_token_bytes:    1
		max_token_bytes:    64
		max_tokens_per_doc: 1024
		max_input_bytes:    8192
		max_output_bytes:   16384
		max_combining_run:  8
		max_stopwords:      8
		stopwords:          []string{}
		stopword_seed:      hash.HashSeed{
			k0: u64(0x1111111111111111)
			k1: u64(0x2222222222222222)
		}
	}
	bm25 := fulltext.Bm25Params{
		k1:       1.2
		b:        0.75
		idf_mode: .lucene_non_negative
	}
	return retrieval.RetrieverConfig{
		tenant_id:     'tenant-1'
		embedder:      emb
		fusion:        search.FusionConfig{
			mode:           .rrf
			rrf_k:          60.0
			lexical_weight: 0.5
			vector_weight:  0.5
			score_norm:     .none_norm
			tie_break:      .id_asc
		}
		max_chunks:    64
		max_top_k:     16
		analyzer_cfg:  az
		vector_cfg:    vector.FlatConfig{
			dim:                 dim
			metric:              .cosine
			fp_mode:             .strict
			normalize:           .raw
			zero_norm:           .reject
			tie_break:           .id_asc
			max_vectors:         64
			max_containers:      64
			memory_budget_bytes: 1024 * 1024
			checksum:            codec.ChecksumPolicy.crc32c
		}
		fulltext_cfg:  fulltext.IndexConfig{
			analyzer:            az
			positions:           .term_freq_only
			bm25:                bm25
			tie_break:           .doc_id_asc
			max_docs:            64
			max_terms:           1024
			max_tags:            64
			query_limits:        fulltext.QueryLimits{
				max_nodes:      32
				max_depth:      8
				max_text_bytes: 1024
			}
			max_containers:      64
			memory_budget_bytes: 1024 * 1024
			hash_seed:           hash.HashSeed{
				k0: u64(0x3333333333333333)
				k1: u64(0x4444444444444444)
			}
			checksum:            codec.ChecksumPolicy.crc32c
		}
		ranker_params: bm25
		ranker_tie:    .doc_id_asc
	}
}

fn run_ai_retrieval_case(mut ctx drift_v.DriftContext, case_id string) ! {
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

	match op {
		'ret_zero_config' {
			if _ := retrieval.new_retriever(retrieval.RetrieverConfig{}) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'ret_cross_tenant_chunk' {
			he := retrieval.new_hash_embedder(32, 'hash-v1')!
			cfg := drift_retriever_cfg(retrieval.hash_embedder_ref(&he), 32)
			mut ret := retrieval.new_retriever(cfg)!
			defer {
				ret.destroy()
			}
			bctx_bg := bctx.background()
			if _ := ret.add_chunk(&bctx_bg, retrieval.ChunkSpec{
				doc_id:         1
				chunk_id:       1
				source_uri:     'doc://1'
				byte_start:     0
				byte_end:       11
				text:           'hello world'
				tenant_id:      'tenant-other'
				data_class:     .internal
				schema_version: 1
			}) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = i64(ret.len())
		}
		'ret_prefilter_blocks_unauthorized' {
			he := retrieval.new_hash_embedder(32, 'hash-v1')!
			cfg := drift_retriever_cfg(retrieval.hash_embedder_ref(&he), 32)
			mut ret := retrieval.new_retriever(cfg)!
			defer {
				ret.destroy()
			}
			bctx_bg := bctx.background()
			ret.add_chunk(&bctx_bg, retrieval.ChunkSpec{
				doc_id:         1
				chunk_id:       1
				source_uri:     'doc://1'
				byte_start:     0
				byte_end:       18
				text:           'alpha safety policy'
				tenant_id:      'tenant-1'
				data_class:     .internal
				schema_version: 1
			})!
			ret.add_chunk(&bctx_bg, retrieval.ChunkSpec{
				doc_id:         2
				chunk_id:       1
				source_uri:     'doc://2'
				byte_start:     0
				byte_end:       19
				text:           'secret safety policy'
				tenant_id:      'tenant-1'
				data_class:     .secret
				schema_version: 1
			})!
			mut allow := bitset.new_bitmap(bitset.BitmapConfig{
				max_containers: 16
			})!
			defer {
				allow.destroy()
			}
			_ = allow.add(1)!
			mut res := ret.search(&bctx_bg, 'safety policy', 5, &allow)!
			defer {
				res.destroy()
			}
			int_out = i64(res.len())
			int_sec = i64(ret.len())
			cit := res.at(0)!
			bool_out = cit.doc_id == 1
		}
		'ret_missing_auth_filter' {
			he := retrieval.new_hash_embedder(32, 'hash-v1')!
			cfg := drift_retriever_cfg(retrieval.hash_embedder_ref(&he), 32)
			mut ret := retrieval.new_retriever(cfg)!
			defer {
				ret.destroy()
			}
			bctx_bg := bctx.background()
			if _ := ret.search(&bctx_bg, 'safety policy', 5, unsafe { nil }) {
				ok = true
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'ret_citation_provenance' {
			he := retrieval.new_hash_embedder(32, 'hash-v1')!
			cfg := drift_retriever_cfg(retrieval.hash_embedder_ref(&he), 32)
			mut ret := retrieval.new_retriever(cfg)!
			defer {
				ret.destroy()
			}
			bctx_bg := bctx.background()
			ret.add_chunk(&bctx_bg, retrieval.ChunkSpec{
				doc_id:         1
				chunk_id:       1
				source_uri:     'doc://1'
				byte_start:     0
				byte_end:       18
				text:           'alpha safety policy'
				tenant_id:      'tenant-1'
				data_class:     .confidential
				schema_version: 1
			})!
			mut allow := bitset.new_bitmap(bitset.BitmapConfig{
				max_containers: 16
			})!
			defer {
				allow.destroy()
			}
			_ = allow.add(1)!
			mut res := ret.search(&bctx_bg, 'safety policy', 1, &allow)!
			defer {
				res.destroy()
			}
			cit := res.at(0)!
			bool_out = ai.is_untrusted(cit.provenance.origin)
				&& cit.provenance.origin == .retrieved_document
			bool_sec = cit.content_digest.is_valid() && cit.provenance.tenant_id == 'tenant-1'
		}
		'ret_eval_recall' {
			he := retrieval.new_hash_embedder(32, 'hash-v1')!
			cfg := drift_retriever_cfg(retrieval.hash_embedder_ref(&he), 32)
			mut ret := retrieval.new_retriever(cfg)!
			defer {
				ret.destroy()
			}
			bctx_bg := bctx.background()
			ret.add_chunk(&bctx_bg, retrieval.ChunkSpec{
				doc_id:         1
				chunk_id:       1
				source_uri:     'doc://1'
				byte_start:     0
				byte_end:       18
				text:           'alpha safety policy'
				tenant_id:      'tenant-1'
				data_class:     .internal
				schema_version: 1
			})!
			mut allow := bitset.new_bitmap(bitset.BitmapConfig{
				max_containers: 16
			})!
			defer {
				allow.destroy()
			}
			_ = allow.add(1)!
			mut res := ret.search(&bctx_bg, 'safety policy', 1, &allow)!
			defer {
				res.destroy()
			}
			rep := res.evaluate_against([u32(1)], 1)!
			int_out = i64(rep.recall_at_k * 1000.0 + 0.5)
			int_sec = i64(rep.ndcg_at_k * 1000.0 + 0.5)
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

fn test_ai_retrieval_contract() ! {
	cases := [
		'zero-config-fails-closed',
		'cross-tenant-chunk-rejected-atomically',
		'pre-retrieval-auth-filter-blocks-disallowed-docs',
		'missing-auth-filter-fails-closed-when-required',
		'citations-carry-untrusted-retrieved-document-provenance',
		'hybrid-retrieval-and-evaluate-at-k-compute-recall-and-ndcg',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ai-retrieval'
		test:     'tools.drift.tests.ai_retrieval_drift_test#test_ai_retrieval_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ai_retrieval_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
