// Module retrieval implements pre-filter-authorized hybrid lexical + dense
// retrieval, optional versioned reranking, verifiable source/span citations,
// and Recall@K / nDCG@K evaluation over radoxv/search.
module retrieval

import ai
import base.context as bctx
import base.errors
import collections.bitset
import inspect
import math
import search
import search.analyzer
import search.fulltext
import search.vector

// Local stable error codes for module ai.retrieval (150900..150999).
pub const err_invalid_config = 150901
pub const err_uninitialized = 150902
pub const err_invalid_input = 150903
pub const err_duplicate_chunk = 150904
pub const err_limit_exceeded = 150905
pub const err_tenant_mismatch = 150906
pub const err_auth_filter_required = 150907
pub const err_dim_mismatch = 150908
pub const err_nan_or_inf = 150909
pub const err_out_of_bounds = 150910
pub const err_invalid_context = 150911
pub const err_canceled = 150912
pub const err_deadline_exceeded = 150913
pub const err_not_implemented = 150999

// EmbedFn computes a dense f64 embedding for text into dst (len == dim).
pub type EmbedFn = fn (self voidptr, ctx &bctx.Context, text string, mut dst []f64) !

// EmbedderRef binds a versioned dense embedder with explicit model_digest and dimension.
pub struct EmbedderRef {
pub:
	self         voidptr = unsafe { nil }
	embed_fn     EmbedFn = unsafe { nil }
	model_digest inspect.Digest
	dim          int
}

// HashEmbedder is a deterministic pure-V hashed n-gram reference embedder.
pub struct HashEmbedder {
mut:
	initialized bool
	dim         int
	digest      inspect.Digest
}

// RerankFn scores a query against candidate chunk texts, writing finite scores into dst.
pub type RerankFn = fn (self voidptr, ctx &bctx.Context, query string, texts []string, mut dst []f64) !

// RerankerRef binds a versioned optional reranker with declared per-item cost.
pub struct RerankerRef {
pub:
	self          voidptr  = unsafe { nil }
	rerank_fn     RerankFn = unsafe { nil }
	version       string
	cost_per_item u64
}

// ChunkSpec describes an indexed document chunk with verifiable byte offsets and tenant scope.
pub struct ChunkSpec {
pub:
	doc_id         u32
	chunk_id       u32
	source_uri     string
	byte_start     int
	byte_end       int
	text           string
	tenant_id      string
	data_class     ai.DataClass
	schema_version u32
}

// Citation links a retrieved hit to its exact source span, digest, score, and untrusted provenance.
pub struct Citation {
pub:
	doc_id         u32
	chunk_id       u32
	source_uri     string
	byte_start     int
	byte_end       int
	text           string
	content_digest inspect.Digest
	score          f64
	provenance     ai.ProvenanceTag
mut:
	owned bool
}

// RetrieverConfig configures tenant scope, embedder, hybrid fusion, and search indices.
// Pre-retrieval authorization filtering via allow_docs is always mandatory on search.
pub struct RetrieverConfig {
pub:
	tenant_id     string
	embedder      EmbedderRef
	fusion        search.FusionConfig
	max_chunks    int
	max_top_k     int
	analyzer_cfg  analyzer.AnalyzerConfig
	vector_cfg    vector.FlatConfig
	fulltext_cfg  fulltext.IndexConfig
	ranker_params fulltext.Bm25Params
	ranker_tie    fulltext.TieBreakPolicy
}

// RetrievalEvalReport summarizes document-deduplicated Recall@K, Precision@K, and binary-relevance nDCG@K.
pub struct RetrievalEvalReport {
pub:
	k              int
	hits_at_k      int
	relevant_total int
	recall_at_k    f64
	precision_at_k f64
	ndcg_at_k      f64
}

// RetrievalResult owns ranked Citations returned by Retriever.search.
pub struct RetrievalResult {
mut:
	initialized bool
	citations   []Citation
	rerank_cost u64
}

struct StoredChunk {
	slot_id        u32
	doc_id         u32
	chunk_id       u32
	source_uri     string
	byte_start     int
	byte_end       int
	text           string
	data_class     ai.DataClass
	content_digest inspect.Digest
}

// Retriever performs pre-filter-authorized hybrid lexical + dense search over radoxv/search.
pub struct Retriever {
mut:
	initialized bool
	cfg         RetrieverConfig
	ft_index    fulltext.Index
	vec_index   vector.FlatIndex
	ranker      fulltext.Ranker
	chunks      []StoredChunk
}

fn clone_str(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn hash_embed_fn(self voidptr, ctx &bctx.Context, text string, mut dst []f64) ! {
	if self == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hash embedder is null')
	}
	h := unsafe { &HashEmbedder(self) }
	if !h.initialized || h.dim <= 0 {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hash embedder is uninitialized')
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if dst.len != h.dim {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'embedder destination dimension mismatch')
	}
	if text == '' {
		return errors.new_literal(err_invalid_input, .invalid_input, 'cannot embed empty text')
	}
	for i in 0 .. dst.len {
		dst[i] = 0.0
	}
	// Character trigram hashing (fallback to unigrams/bigrams for short strings).
	n := text.len
	if n < 3 {
		for i in 0 .. n {
			mut hv := u64(0xcbf29ce484222325) ^ u64(text[i])
			hv *= u64(0x100000001b3)
			hv ^= hv >> 33
			hv *= u64(0xff51afd7ed558ccd)
			hv ^= hv >> 33
			bucket := int(hv % u64(h.dim))
			sign := if (hv & u64(1)) == 0 { 1.0 } else { -1.0 }
			dst[bucket] += sign
		}
	} else {
		for i := 0; i <= n - 3; i++ {
			mut hv := u64(0xcbf29ce484222325)
			hv = (hv ^ u64(text[i])) * u64(0x100000001b3)
			hv = (hv ^ u64(text[i + 1])) * u64(0x100000001b3)
			hv = (hv ^ u64(text[i + 2])) * u64(0x100000001b3)
			hv ^= hv >> 33
			hv *= u64(0xff51afd7ed558ccd)
			hv ^= hv >> 33
			bucket := int(hv % u64(h.dim))
			sign := if (hv & u64(1)) == 0 { 1.0 } else { -1.0 }
			dst[bucket] += sign
		}
	}
	// Word-level hashing for lexical boost.
	mut tok_start := -1
	for i := 0; i <= n; i++ {
		is_sep := i == n || text[i] <= ` `
		if !is_sep && tok_start < 0 {
			tok_start = i
		} else if is_sep && tok_start >= 0 {
			mut hv := u64(0x9e3779b97f4a7c15)
			for j := tok_start; j < i; j++ {
				mut b := text[j]
				if b >= `A` && b <= `Z` {
					b = b + 32
				}
				hv = (hv ^ u64(b)) * u64(0x100000001b3)
			}
			hv ^= hv >> 30
			hv *= u64(0xbf58476d1ce4e5b9)
			hv ^= hv >> 27
			bucket := int(hv % u64(h.dim))
			sign := if (hv & u64(1)) == 0 { 1.0 } else { -1.0 }
			dst[bucket] += sign * 2.0
			tok_start = -1
		}
	}
	mut sum_sq := 0.0
	for v in dst {
		sum_sq += v * v
	}
	if sum_sq == 0.0 || !math.is_finite(sum_sq) {
		for i in 0 .. dst.len {
			dst[i] = 0.0
		}
		dst[0] = 1.0
		return
	}
	inv_norm := 1.0 / math.sqrt(sum_sq)
	for i in 0 .. dst.len {
		dst[i] *= inv_norm
		if !math.is_finite(dst[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite embedding value')
		}
	}
}

// validate checks EmbedderRef function pointer, valid model_digest, and positive dim.
pub fn (e EmbedderRef) validate() ! {
	if e.embed_fn == unsafe { nil } || !e.model_digest.is_valid() || e.dim <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid embedder reference')
	}
}

// new_hash_embedder constructs a deterministic pure-V reference embedder of dimension dim.
pub fn new_hash_embedder(dim int, model_tag string) !HashEmbedder {
	if dim <= 0 || model_tag == '' {
		return errors.new_literal(err_invalid_config, .invalid_input, 'hash embedder requires positive dim and non-empty model_tag')
	}
	return HashEmbedder{
		initialized: true
		dim:         dim
		digest:      ai.digest_str(model_tag)
	}
}

// hash_embedder_ref returns a non-Result borrowed EmbedderRef pointing to h (h must outlive Retriever).
pub fn hash_embedder_ref(h &HashEmbedder) EmbedderRef {
	return EmbedderRef{
		self:         voidptr(h)
		embed_fn:     hash_embed_fn
		model_digest: h.digest
		dim:          h.dim
	}
}

// validate checks RerankerRef function pointer and version identifier.
pub fn (r RerankerRef) validate() ! {
	if r.rerank_fn == unsafe { nil } || !ai.is_safe_id(r.version) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid reranker reference')
	}
}

// validate checks ChunkSpec identifiers, half-open byte offsets, text, tenant, and data class.
pub fn (c ChunkSpec) validate() ! {
	if c.doc_id == 0 || c.chunk_id == 0 || !ai.is_safe_id(c.source_uri) || c.byte_start < 0
		|| c.byte_end <= c.byte_start || c.text == '' || !ai.is_safe_id(c.tenant_id)
		|| c.data_class == .unset || c.schema_version == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid chunk spec')
	}
}

// destroy releases owned Citation strings idempotently under -gc none.
pub fn (mut c Citation) destroy() {
	if !c.owned {
		return
	}
	c.owned = false
	free_str(c.source_uri)
	free_str(c.text)
	free_str(c.provenance.source_id)
	free_str(c.provenance.tenant_id)
	c = Citation{}
}

// validate checks RetrieverConfig tenant, embedder, search configs, and ceilings.
pub fn (c RetrieverConfig) validate() ! {
	if !ai.is_safe_id(c.tenant_id) || c.max_chunks <= 0 || c.max_top_k <= 0
		|| c.ranker_tie == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid retriever config')
	}
	c.embedder.validate()!
	c.fusion.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid fusion config')
	}
	c.analyzer_cfg.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid analyzer config')
	}
	c.vector_cfg.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid vector config')
	}
	c.fulltext_cfg.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid fulltext config')
	}
	c.ranker_params.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid ranker params')
	}
	if c.vector_cfg.dim != c.embedder.dim {
		return errors.new_literal(err_invalid_config, .invalid_input, 'vector_cfg.dim must equal embedder.dim')
	}
}

// is_valid reports whether RetrievalResult is initialized.
pub fn (r &RetrievalResult) is_valid() bool {
	return r.initialized
}

// len returns the number of Citations in RetrievalResult.
pub fn (r &RetrievalResult) len() int {
	return r.citations.len
}

// at returns the Citation at index, or err_out_of_bounds.
pub fn (r &RetrievalResult) at(index int) !Citation {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'retrieval result is uninitialized')
	}
	if index < 0 || index >= r.citations.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'citation index out of bounds')
	}
	return r.citations[index]
}

// evaluate_against deduplicates retrieved doc_ids in ranked order and computes Recall@K, Precision@K, and nDCG@K.
pub fn (r &RetrievalResult) evaluate_against(relevant_doc_ids []u32, k int) !RetrievalEvalReport {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'retrieval result is uninitialized')
	}
	if k <= 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'k must be > 0')
	}
	for i in 0 .. relevant_doc_ids.len {
		if relevant_doc_ids[i] == 0 {
			return errors.new_literal(err_invalid_input, .invalid_input, 'relevant_doc_ids must be non-zero')
		}
		for j := i + 1; j < relevant_doc_ids.len; j++ {
			if relevant_doc_ids[i] == relevant_doc_ids[j] {
				return errors.new_literal(err_invalid_input, .invalid_input, 'duplicate id in relevant_doc_ids')
			}
		}
	}
	seen_cap := if k < r.citations.len { k } else { r.citations.len }
	mut seen_docs := []u32{cap: seen_cap}
	defer {
		unsafe {
			if seen_docs.cap > 0 {
				seen_docs.free()
			}
		}
	}
	mut hits_at_k := 0
	mut dcg := 0.0
	for c in r.citations {
		if seen_docs.len >= k {
			break
		}
		mut dup := false
		for d in seen_docs {
			if d == c.doc_id {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		rank_idx := seen_docs.len
		seen_docs << c.doc_id
		mut is_rel := false
		for rel_id in relevant_doc_ids {
			if rel_id == c.doc_id {
				is_rel = true
				break
			}
		}
		if is_rel {
			hits_at_k++
			dcg += 1.0 / math.log2(f64(rank_idx + 2))
		}
	}
	mut idcg := 0.0
	ideal_n := if k < relevant_doc_ids.len { k } else { relevant_doc_ids.len }
	for i in 0 .. ideal_n {
		idcg += 1.0 / math.log2(f64(i + 2))
	}
	recall := if relevant_doc_ids.len == 0 {
		if seen_docs.len == 0 { 1.0 } else { 0.0 }
	} else {
		f64(hits_at_k) / f64(relevant_doc_ids.len)
	}
	precision := f64(hits_at_k) / f64(k)
	ndcg := if idcg == 0.0 {
		if relevant_doc_ids.len == 0 && seen_docs.len == 0 { 1.0 } else { 0.0 }
	} else {
		dcg / idcg
	}
	return RetrievalEvalReport{
		k:              k
		hits_at_k:      hits_at_k
		relevant_total: relevant_doc_ids.len
		recall_at_k:    recall
		precision_at_k: precision
		ndcg_at_k:      ndcg
	}
}

// destroy releases all Citations in RetrievalResult idempotently under -gc none.
pub fn (mut r RetrievalResult) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	for mut c in r.citations {
		c.destroy()
	}
	unsafe {
		if r.citations.cap > 0 {
			r.citations.free()
		}
	}
	r.citations = []Citation{}
}

// new_retriever constructs an initialized hybrid Retriever backed by search.fulltext and search.vector.
pub fn new_retriever(cfg RetrieverConfig) !Retriever {
	cfg.validate()!
	mut ft_index := fulltext.new_index(cfg.fulltext_cfg)!
	mut ok := false
	defer {
		if !ok {
			ft_index.destroy()
		}
	}
	mut vec_index := vector.new_flat_index(cfg.vector_cfg)!
	defer {
		if !ok {
			vec_index.destroy()
		}
	}
	ranker := fulltext.new_ranker(cfg.ranker_params, cfg.ranker_tie)!
	owned_cfg := RetrieverConfig{
		...cfg
		tenant_id: clone_str(cfg.tenant_id)
	}
	ok = true
	return Retriever{
		initialized: true
		cfg:         owned_cfg
		ft_index:    ft_index
		vec_index:   vec_index
		ranker:      ranker
		chunks:      []StoredChunk{cap: 16}
	}
}

// is_valid reports whether Retriever is initialized.
pub fn (r &Retriever) is_valid() bool {
	return r.initialized
}

// len returns the number of indexed chunks.
pub fn (r &Retriever) len() int {
	return r.chunks.len
}

fn (mut r Retriever) append_stored_chunk(sc StoredChunk) {
	if r.chunks.len < r.chunks.cap {
		r.chunks << sc
		return
	}
	new_cap := if r.chunks.cap == 0 { 16 } else { r.chunks.cap * 2 }
	mut next := []StoredChunk{len: r.chunks.len + 1, cap: new_cap}
	for i in 0 .. r.chunks.len {
		next[i] = r.chunks[i]
	}
	next[r.chunks.len] = sc
	unsafe {
		if r.chunks.cap > 0 {
			r.chunks.free()
		}
	}
	r.chunks = next
}

// add_chunk validates, embeds, and indexes a chunk atomically into lexical and dense indices.
pub fn (mut r Retriever) add_chunk(ctx &bctx.Context, spec ChunkSpec) ! {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'retriever is uninitialized')
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	spec.validate()!
	if spec.tenant_id != r.cfg.tenant_id {
		return errors.new_literal(err_tenant_mismatch, .conflict, 'chunk tenant_id does not match retriever tenant_id')
	}
	if r.chunks.len >= r.cfg.max_chunks {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'retriever max_chunks exceeded')
	}
	for ch in r.chunks {
		if ch.doc_id == spec.doc_id && ch.chunk_id == spec.chunk_id {
			return errors.new_literal(err_duplicate_chunk, .conflict, 'duplicate (doc_id, chunk_id) chunk')
		}
	}
	slot_id := u32(r.chunks.len + 1)
	mut vec := []f64{len: r.cfg.embedder.dim, cap: r.cfg.embedder.dim}
	defer {
		unsafe {
			vec.free()
		}
	}
	r.cfg.embedder.embed_fn(r.cfg.embedder.self, ctx, spec.text, mut vec)!
	for v in vec {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite embedding element')
		}
	}
	mut pdoc := r.ft_index.prepare_add(fulltext.Document{
		id:   slot_id
		body: spec.text
		tags: []string{}
	})!
	mut pvec := r.vec_index.prepare_add(slot_id, vec) or {
		pdoc.destroy()
		return err
	}
	r.ft_index.commit_prepared(mut pdoc) or {
		pdoc.destroy()
		pvec.destroy()
		return err
	}
	r.vec_index.commit_prepared(mut pvec) or {
		pvec.destroy()
		_ = r.ft_index.remove(slot_id) or {
			errors.destroy_error(err)
			fulltext.RemoveResult{}
		}
		return err
	}
	r.append_stored_chunk(StoredChunk{
		slot_id:        slot_id
		doc_id:         spec.doc_id
		chunk_id:       spec.chunk_id
		source_uri:     clone_str(spec.source_uri)
		byte_start:     spec.byte_start
		byte_end:       spec.byte_end
		text:           clone_str(spec.text)
		data_class:     spec.data_class
		content_digest: ai.digest_str(spec.text)
	})
}

struct RerankCandidate {
	chunk_idx int
	score     f64
}

fn (r &Retriever) search_internal(ctx &bctx.Context, query string, k int, allow_docs &bitset.Bitmap, has_reranker bool, reranker RerankerRef) !RetrievalResult {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'retriever is uninitialized')
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if query == '' || k <= 0 || k > r.cfg.max_top_k {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid search query or k')
	}
	if allow_docs == unsafe { nil } || !allow_docs.is_valid() {
		return errors.new_literal(err_auth_filter_required, .conflict, 'mandatory pre-retrieval allow_docs bitmap is required')
	}
	if has_reranker {
		reranker.validate()!
	}
	if r.chunks.len == 0 {
		return RetrievalResult{
			initialized: true
			citations:   []Citation{}
			rerank_cost: 0
		}
	}
	slot_allow_val := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: r.cfg.vector_cfg.max_containers
	})!
	mut slot_allow := unsafe { &bitset.Bitmap(malloc(int(sizeof(bitset.Bitmap)))) }
	unsafe {
		*slot_allow = slot_allow_val
	}
	for ch in r.chunks {
		if allow_docs.contains(ch.doc_id) {
			_ = slot_allow.add(ch.slot_id) or {
				slot_allow.destroy()
				unsafe { free(slot_allow) }
				return err
			}
		}
	}
	if slot_allow.cardinality() == 0 {
		slot_allow.destroy()
		unsafe { free(slot_allow) }
		return RetrievalResult{
			initialized: true
			citations:   []Citation{}
			rerank_cost: 0
		}
	}
	mut qvec := []f64{len: r.cfg.embedder.dim, cap: r.cfg.embedder.dim}
	defer {
		unsafe {
			qvec.free()
		}
	}
	r.cfg.embedder.embed_fn(r.cfg.embedder.self, ctx, query, mut qvec) or {
		slot_allow.destroy()
		unsafe { free(slot_allow) }
		return err
	}
	for v in qvec {
		if !math.is_finite(v) {
			slot_allow.destroy()
			unsafe { free(slot_allow) }
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite query embedding element')
		}
	}
	eff_k := if k < r.chunks.len { k } else { r.chunks.len }
	fetch_k := if has_reranker {
		max_allowed := if r.cfg.max_top_k < r.chunks.len { r.cfg.max_top_k } else { r.chunks.len }
		if eff_k <= max_allowed / 2 {
			eff_k * 2
		} else {
			max_allowed
		}
	} else {
		eff_k
	}
	mut ft_res := r.ft_index.search_text_filtered(ctx, query, .any_term, slot_allow, fulltext.SearchOptions{
		top_k:     fetch_k
		threshold: .none_threshold
		min_score: 0.0
	}) or {
		slot_allow.destroy()
		unsafe { free(slot_allow) }
		return err
	}
	defer {
		ft_res.destroy()
	}
	mut vec_res := r.vec_index.nearest_filtered(ctx, qvec, fetch_k, slot_allow) or {
		slot_allow.destroy()
		unsafe { free(slot_allow) }
		return err
	}
	slot_allow.destroy()
	unsafe { free(slot_allow) }
	defer {
		vec_res.destroy()
	}
	mut fused := search.fuse(ft_res.hits_view(), vec_res.neighbors_view(), fetch_k, r.cfg.fusion)!
	defer {
		fused.destroy()
	}
	hits := fused.hits_view()
	if hits.len == 0 {
		return RetrievalResult{
			initialized: true
			citations:   []Citation{}
			rerank_cost: 0
		}
	}
	mut cands := []RerankCandidate{len: hits.len, cap: hits.len}
	defer {
		unsafe {
			cands.free()
		}
	}
	for i in 0 .. hits.len {
		slot := hits[i].id
		if slot == 0 || int(slot) > r.chunks.len {
			return errors.new_literal(err_out_of_bounds, .internal, 'fused slot_id out of bounds')
		}
		cands[i] = RerankCandidate{
			chunk_idx: int(slot) - 1
			score:     hits[i].score
		}
	}
	mut rerank_cost := u64(0)
	if has_reranker {
		if reranker.cost_per_item > 0 && u64(cands.len) > max_u64 / reranker.cost_per_item {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rerank cost overflow')
		}
		rerank_cost = u64(cands.len) * reranker.cost_per_item
		mut texts := []string{len: cands.len, cap: cands.len}
		mut scores := []f64{len: cands.len, cap: cands.len}
		defer {
			for ts in texts {
				free_str(ts)
			}
			unsafe {
				(&array(&texts)).free()
				scores.free()
			}
		}
		for i in 0 .. cands.len {
			texts[i] = clone_str(r.chunks[cands[i].chunk_idx].text)
		}
		reranker.rerank_fn(reranker.self, ctx, query, texts, mut scores)!
		for i in 0 .. cands.len {
			if !math.is_finite(scores[i]) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite reranker score')
			}
			cands[i] = RerankCandidate{
				chunk_idx: cands[i].chunk_idx
				score:     scores[i]
			}
		}
		for i := 0; i < cands.len; i++ {
			for j := i + 1; j < cands.len; j++ {
				if cands[j].score > cands[i].score
					|| (cands[j].score == cands[i].score && cands[j].chunk_idx < cands[i].chunk_idx) {
					tmp := cands[i]
					cands[i] = cands[j]
					cands[j] = tmp
				}
			}
		}
	}
	out_n := if k < cands.len { k } else { cands.len }
	mut citations := []Citation{len: out_n, cap: out_n}
	for i in 0 .. out_n {
		ch := &r.chunks[cands[i].chunk_idx]
		citations[i] = Citation{
			doc_id:         ch.doc_id
			chunk_id:       ch.chunk_id
			source_uri:     clone_str(ch.source_uri)
			byte_start:     ch.byte_start
			byte_end:       ch.byte_end
			text:           clone_str(ch.text)
			content_digest: ch.content_digest
			score:          cands[i].score
			provenance:     ai.ProvenanceTag{
				origin:         .retrieved_document
				data_class:     ch.data_class
				source_id:      clone_str(ch.source_uri)
				tenant_id:      clone_str(r.cfg.tenant_id)
				content_digest: ch.content_digest
			}
			owned:          true
		}
	}
	return RetrievalResult{
		initialized: true
		citations:   citations
		rerank_cost: rerank_cost
	}
}

// search executes pre-filter-authorized hybrid search, returning only chunks permitted by allow_docs.
pub fn (r &Retriever) search(ctx &bctx.Context, query string, k int, allow_docs &bitset.Bitmap) !RetrievalResult {
	return r.search_internal(ctx, query, k, allow_docs, false, RerankerRef{})
}

// search_with_rerank executes pre-filter-authorized hybrid search followed by versioned reranking.
pub fn (r &Retriever) search_with_rerank(ctx &bctx.Context, query string, k int, allow_docs &bitset.Bitmap, reranker RerankerRef) !RetrievalResult {
	return r.search_internal(ctx, query, k, allow_docs, true, reranker)
}

// destroy releases Retriever indices and chunk metadata idempotently under -gc none.
pub fn (mut r Retriever) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.ft_index.destroy()
	r.vec_index.destroy()
	for ch in r.chunks {
		free_str(ch.source_uri)
		free_str(ch.text)
	}
	unsafe {
		if r.chunks.cap > 0 {
			r.chunks.free()
		}
	}
	r.chunks = []StoredChunk{}
	free_str(r.cfg.tenant_id)
	r.cfg = RetrieverConfig{}
}
