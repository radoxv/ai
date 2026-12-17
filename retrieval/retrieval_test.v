module retrieval

import ai
import base.context as bctx
import base.errors
import codec
import collections.bitset
import collections.hash
import search
import search.analyzer
import search.fulltext
import search.vector

fn make_analyzer_cfg() analyzer.AnalyzerConfig {
	return analyzer.AnalyzerConfig{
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
}

fn make_retriever_cfg(emb EmbedderRef, dim int) RetrieverConfig {
	az := make_analyzer_cfg()
	bm25 := fulltext.Bm25Params{
		k1:       1.2
		b:        0.75
		idf_mode: .lucene_non_negative
	}
	return RetrieverConfig{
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

fn mock_rerank_fn(self voidptr, ctx &bctx.Context, query string, texts []string, mut dst []f64) ! {
	_ = self
	_ = ctx
	_ = query
	for i in 0 .. texts.len {
		if texts[i].contains('rerank-boost') {
			dst[i] = 100.0
		} else {
			dst[i] = 1.0 / f64(i + 2)
		}
	}
}

fn test_zero_config_fails_closed() {
	if _ := new_retriever(RetrieverConfig{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_cross_tenant_and_duplicate_chunk_rejected() ! {
	he := new_hash_embedder(32, 'hash-v1')!
	cfg := make_retriever_cfg(hash_embedder_ref(&he), 32)
	mut ret := new_retriever(cfg)!
	defer {
		ret.destroy()
	}
	ctx := bctx.background()
	if _ := ret.add_chunk(&ctx, ChunkSpec{
		doc_id:         1
		chunk_id:       1
		source_uri:     'doc://1'
		byte_start:     0
		byte_end:       10
		text:           'hello world'
		tenant_id:      'tenant-other'
		data_class:     .internal
		schema_version: 1
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_tenant_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert ret.len() == 0

	c1 := ChunkSpec{
		doc_id:         1
		chunk_id:       1
		source_uri:     'doc://1'
		byte_start:     0
		byte_end:       11
		text:           'hello world'
		tenant_id:      'tenant-1'
		data_class:     .internal
		schema_version: 1
	}
	ret.add_chunk(&ctx, c1)!
	if _ := ret.add_chunk(&ctx, c1) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_chunk
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert ret.len() == 1
}

fn test_prefilter_multi_chunk_and_overlapping_ids() ! {
	he_val := new_hash_embedder(32, 'hash-v1')!
	mut he := unsafe { &HashEmbedder(malloc(int(sizeof(HashEmbedder)))) }
	unsafe {
		*he = he_val
	}
	defer {
		unsafe { free(he) }
	}
	cfg := make_retriever_cfg(hash_embedder_ref(he), 32)
	ret_val := new_retriever(cfg)!
	mut ret := unsafe { &Retriever(malloc(int(sizeof(Retriever)))) }
	unsafe {
		*ret = ret_val
	}
	defer {
		ret.destroy()
		unsafe { free(ret) }
	}
	mut ctx := unsafe { &bctx.Context(malloc(int(sizeof(bctx.Context)))) }
	unsafe {
		*ctx = bctx.background()
	}
	defer {
		unsafe { free(ctx) }
	}

	// Multiple chunks per doc & overlapping numeric doc_id/chunk_id (1,1), (1,2), (2,1), (2,2).
	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         1
		chunk_id:       1
		source_uri:     'doc://1'
		byte_start:     0
		byte_end:       24
		text:           'alpha safety policy rule'
		tenant_id:      'tenant-1'
		data_class:     .confidential
		schema_version: 1
	})!
	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         1
		chunk_id:       2
		source_uri:     'doc://1'
		byte_start:     24
		byte_end:       49
		text:           'beta safety policy check'
		tenant_id:      'tenant-1'
		data_class:     .confidential
		schema_version: 1
	})!
	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         2
		chunk_id:       1
		source_uri:     'doc://2'
		byte_start:     0
		byte_end:       27
		text:           'secret safety policy token'
		tenant_id:      'tenant-1'
		data_class:     .secret
		schema_version: 1
	})!
	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         2
		chunk_id:       2
		source_uri:     'doc://2'
		byte_start:     27
		byte_end:       53
		text:           'rerank-boost safety policy'
		tenant_id:      'tenant-1'
		data_class:     .secret
		schema_version: 1
	})!

	// Missing auth filter fails closed.
	if _ := ret.search(ctx, 'safety policy', 3, unsafe { nil }) {
		assert false
	} else {
		assert errors.code_of(err) == err_auth_filter_required
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	allow_val := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: 16
	})!
	mut allow := unsafe { &bitset.Bitmap(malloc(int(sizeof(bitset.Bitmap)))) }
	unsafe {
		*allow = allow_val
	}
	_ = allow.add(1)!

	res_val := ret.search(ctx, 'safety policy', 4, allow)!
	mut res := unsafe { &RetrievalResult(malloc(int(sizeof(RetrievalResult)))) }
	unsafe {
		*res = res_val
	}
	allow.destroy()
	unsafe { free(allow) }
	assert res.is_valid()
	assert res.len() == 2
	for i in 0 .. res.len() {
		cit := res.at(i)!
		assert cit.doc_id == 1
		assert ai.is_untrusted(cit.provenance.origin)
		assert cit.provenance.origin == .retrieved_document
		assert cit.provenance.tenant_id == 'tenant-1'
		assert cit.content_digest.is_valid()
	}

	// Evaluate deduplicates doc_id=1 across its 2 chunks.
	mut rel := [u32(1)]
	defer {
		unsafe { rel.free() }
	}
	rep := res.evaluate_against(rel, 1)!
	res.destroy()
	unsafe { free(res) }
	assert rep.hits_at_k == 1
	assert rep.recall_at_k == 1.0
	assert rep.precision_at_k == 1.0
	assert rep.ndcg_at_k == 1.0

	// Rerank with allow={2}.
	allow2_val := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: 16
	})!
	mut allow2 := unsafe { &bitset.Bitmap(malloc(int(sizeof(bitset.Bitmap)))) }
	unsafe {
		*allow2 = allow2_val
	}
	_ = allow2.add(2)!
	rr := RerankerRef{
		rerank_fn:     mock_rerank_fn
		version:       'rerank-v1'
		cost_per_item: 5
	}
	rres_val := ret.search_with_rerank(ctx, 'safety policy', 2, allow2, rr)!
	mut rres := unsafe { &RetrievalResult(malloc(int(sizeof(RetrievalResult)))) }
	unsafe {
		*rres = rres_val
	}
	allow2.destroy()
	unsafe { free(allow2) }
	assert rres.len() == 2
	top := rres.at(0)!
	assert top.doc_id == 2
	assert top.chunk_id == 2
	assert top.score == 100.0
	rres.destroy()
	unsafe { free(rres) }
}

struct RerankRecorder {
mut:
	texts []string
}

fn recording_rerank_fn(self voidptr, ctx &bctx.Context, query string, texts []string, mut dst []f64) ! {
	_ = ctx
	_ = query
	mut rec := unsafe { &RerankRecorder(self) }
	for i in 0 .. texts.len {
		if texts[i] != '' {
			rec.texts << texts[i].clone()
		}
		dst[i] = 1.0 / f64(i + 1)
	}
}

fn test_reranker_never_sees_unauthorized_chunks() ! {
	he_val := new_hash_embedder(32, 'hash-v1')!
	mut he := unsafe { &HashEmbedder(malloc(int(sizeof(HashEmbedder)))) }
	unsafe {
		*he = he_val
	}
	defer {
		unsafe { free(he) }
	}
	cfg := make_retriever_cfg(hash_embedder_ref(he), 32)
	ret_val := new_retriever(cfg)!
	mut ret := unsafe { &Retriever(malloc(int(sizeof(Retriever)))) }
	unsafe {
		*ret = ret_val
	}
	defer {
		ret.destroy()
		unsafe { free(ret) }
	}
	mut ctx := unsafe { &bctx.Context(malloc(int(sizeof(bctx.Context)))) }
	unsafe {
		*ctx = bctx.background()
	}
	defer {
		unsafe { free(ctx) }
	}

	// Unsafe source_uri with spaces is rejected.
	bad_chunk := ChunkSpec{
		doc_id:         99
		chunk_id:       1
		source_uri:     'doc://bad uri with spaces'
		byte_start:     0
		byte_end:       5
		text:           'hello'
		tenant_id:      'tenant-1'
		data_class:     .internal
		schema_version: 1
	}
	if _ := ret.add_chunk(ctx, bad_chunk) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_input
		errors.destroy_error(err)
	}

	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         1
		chunk_id:       1
		source_uri:     'doc://1'
		byte_start:     0
		byte_end:       19
		text:           'public doc1 chunk a'
		tenant_id:      'tenant-1'
		data_class:     .internal
		schema_version: 1
	})!
	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         1
		chunk_id:       2
		source_uri:     'doc://1'
		byte_start:     19
		byte_end:       38
		text:           'public doc1 chunk b'
		tenant_id:      'tenant-1'
		data_class:     .internal
		schema_version: 1
	})!
	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         2
		chunk_id:       1
		source_uri:     'doc://2'
		byte_start:     0
		byte_end:       24
		text:           'top-secret doc2 forbidden'
		tenant_id:      'tenant-1'
		data_class:     .secret
		schema_version: 1
	})!

	// Partial allowlist {1}: doc 2 text must never reach rerank_fn.
	mut rec := unsafe { &RerankRecorder(malloc(int(sizeof(RerankRecorder)))) }
	unsafe {
		*rec = RerankRecorder{
			texts: []string{cap: 8}
		}
	}
	defer {
		unsafe {
			rec.texts.free()
			free(rec)
		}
	}
	rr := RerankerRef{
		self:          voidptr(rec)
		rerank_fn:     recording_rerank_fn
		version:       'rec-v1'
		cost_per_item: 1
	}
	allow1_val := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: 16
	})!
	mut allow1 := unsafe { &bitset.Bitmap(malloc(int(sizeof(bitset.Bitmap)))) }
	unsafe {
		*allow1 = allow1_val
	}
	_ = allow1.add(1)!
	r1_val := ret.search_with_rerank(ctx, 'doc1 chunk', 4, allow1, rr)!
	mut r1 := unsafe { &RetrievalResult(malloc(int(sizeof(RetrievalResult)))) }
	unsafe {
		*r1 = r1_val
	}
	allow1.destroy()
	unsafe { free(allow1) }
	r1.destroy()
	unsafe { free(r1) }
	assert rec.texts.len == 2
	for t in rec.texts {
		assert !t.contains('top-secret')
		assert !t.contains('doc2')
	}

	// Empty allowlist {}: rerank_fn must receive zero texts.
	unsafe { rec.texts.free() }
	rec.texts = []string{cap: 4}
	allow_empty_val := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: 16
	})!
	mut allow_empty := unsafe { &bitset.Bitmap(malloc(int(sizeof(bitset.Bitmap)))) }
	unsafe {
		*allow_empty = allow_empty_val
	}
	r2_val := ret.search_with_rerank(ctx, 'doc1 chunk', 4, allow_empty, rr)!
	mut r2 := unsafe { &RetrievalResult(malloc(int(sizeof(RetrievalResult)))) }
	unsafe {
		*r2 = r2_val
	}
	allow_empty.destroy()
	unsafe { free(allow_empty) }
	assert r2.len() == 0
	r2.destroy()
	unsafe { free(r2) }
	assert rec.texts.len == 0
}

fn test_search_rerank_overflow_guards_and_large_eval_k() ! {
	he_val := new_hash_embedder(16, 'hash-ovf-v1')!
	mut he := unsafe { &HashEmbedder(malloc(int(sizeof(HashEmbedder)))) }
	unsafe {
		*he = he_val
	}
	defer {
		unsafe { free(he) }
	}
	mut cfg := make_retriever_cfg(hash_embedder_ref(he), 16)
	cfg = RetrieverConfig{
		...cfg
		max_top_k: max_int
	}
	ret_val := new_retriever(cfg)!
	mut ret := unsafe { &Retriever(malloc(int(sizeof(Retriever)))) }
	unsafe {
		*ret = ret_val
	}
	defer {
		ret.destroy()
		unsafe { free(ret) }
	}
	ctx_val := bctx.background()
	mut ctx := unsafe { &bctx.Context(malloc(int(sizeof(bctx.Context)))) }
	unsafe {
		*ctx = ctx_val
	}
	defer {
		ctx.destroy()
		unsafe { free(ctx) }
	}
	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         1
		chunk_id:       1
		source_uri:     'doc://1'
		byte_start:     0
		byte_end:       12
		text:           'alpha beta 1'
		tenant_id:      'tenant-1'
		data_class:     .internal
		schema_version: 1
	})!
	ret.add_chunk(ctx, ChunkSpec{
		doc_id:         2
		chunk_id:       1
		source_uri:     'doc://2'
		byte_start:     0
		byte_end:       12
		text:           'alpha beta 2'
		tenant_id:      'tenant-1'
		data_class:     .internal
		schema_version: 1
	})!

	allow_val := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: 16
	})!
	mut allow := unsafe { &bitset.Bitmap(malloc(int(sizeof(bitset.Bitmap)))) }
	unsafe {
		*allow = allow_val
	}
	defer {
		allow.destroy()
		unsafe { free(allow) }
	}
	_ = allow.add(1)!
	_ = allow.add(2)!

	mut rec := unsafe { &RerankRecorder(malloc(int(sizeof(RerankRecorder)))) }
	unsafe {
		*rec = RerankRecorder{
			texts: []string{cap: 4}
		}
	}
	defer {
		unsafe {
			rec.texts.free()
			free(rec)
		}
	}

	// 1. k > max_int / 2 with reranker MUST NOT trigger signed integer overflow in k * 2.
	rr_ok := RerankerRef{
		self:          voidptr(rec)
		rerank_fn:     recording_rerank_fn
		version:       'rec-ok'
		cost_per_item: 1
	}
	res_val := ret.search_with_rerank(ctx, 'alpha beta', max_int / 2 + 1, allow, rr_ok)!
	mut res := unsafe { &RetrievalResult(malloc(int(sizeof(RetrievalResult)))) }
	unsafe {
		*res = res_val
	}
	defer {
		res.destroy()
		unsafe { free(res) }
	}
	assert res.len() == 2

	// 2. Large k in evaluate_against MUST NOT attempt unbounded O(k) allocation.
	rel := [u32(1)]
	defer {
		unsafe { rel.free() }
	}
	ev := res.evaluate_against(rel, 1_000_000_000)!
	assert ev.hits_at_k == 1
	assert ev.recall_at_k == 1.0

	// 3. Rerank cost multiplication overflow (2 * max_u64) MUST fail closed BEFORE invoking rerank_fn.
	before_ovf_calls := rec.texts.len
	rr_ovf := RerankerRef{
		self:          voidptr(rec)
		rerank_fn:     recording_rerank_fn
		version:       'rec-ovf'
		cost_per_item: max_u64
	}
	if mut res_bad := ret.search_with_rerank(ctx, 'alpha beta', 2, allow, rr_ovf) {
		res_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert rec.texts.len == before_ovf_calls
}
