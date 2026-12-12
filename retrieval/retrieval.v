// Module retrieval implements pre-filter-authorized hybrid lexical + dense
// retrieval, optional versioned reranking, verifiable source/span citations,
// and Recall@K / nDCG@K evaluation over radoxv/search.
module retrieval

import ai
import base.context as bctx
import base.errors
import collections.bitset
import inspect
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

// validate checks EmbedderRef function pointer, valid model_digest, and positive dim.
pub fn (e EmbedderRef) validate() ! {
	_ = e
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_hash_embedder constructs a deterministic pure-V reference embedder of dimension dim.
pub fn new_hash_embedder(dim int, model_tag string) !HashEmbedder {
	_ = dim
	_ = model_tag
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// hash_embedder_ref returns a non-Result borrowed EmbedderRef pointing to h (h must outlive Retriever).
pub fn hash_embedder_ref(h &HashEmbedder) EmbedderRef {
	return EmbedderRef{
		self:         voidptr(h)
		model_digest: h.digest
		dim:          h.dim
	}
}

// validate checks RerankerRef function pointer and version identifier.
pub fn (r RerankerRef) validate() ! {
	_ = r
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks ChunkSpec identifiers, half-open byte offsets, text, tenant, and data class.
pub fn (c ChunkSpec) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases owned Citation strings idempotently under -gc none.
pub fn (mut c Citation) destroy() {
	if !c.owned {
		return
	}
	c.owned = false
	c = Citation{}
}

// validate checks RetrieverConfig tenant, embedder, search configs, and ceilings.
pub fn (c RetrieverConfig) validate() ! {
	_ = c
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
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
	_ = r
	_ = index
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// evaluate_against deduplicates retrieved doc_ids in ranked order and computes Recall@K, Precision@K, and nDCG@K.
pub fn (r &RetrievalResult) evaluate_against(relevant_doc_ids []u32, k int) !RetrievalEvalReport {
	_ = r
	_ = relevant_doc_ids
	_ = k
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases all Citations in RetrievalResult idempotently under -gc none.
pub fn (mut r RetrievalResult) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.citations = []Citation{}
}

// new_retriever constructs an initialized hybrid Retriever backed by search.fulltext and search.vector.
pub fn new_retriever(cfg RetrieverConfig) !Retriever {
	_ = cfg
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether Retriever is initialized.
pub fn (r &Retriever) is_valid() bool {
	return r.initialized
}

// len returns the number of indexed chunks.
pub fn (r &Retriever) len() int {
	return r.chunks.len
}

// add_chunk validates, embeds, and indexes a chunk atomically into lexical and dense indices.
pub fn (mut r Retriever) add_chunk(ctx &bctx.Context, spec ChunkSpec) ! {
	_ = r
	_ = ctx
	_ = spec
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// search executes pre-filter-authorized hybrid search, returning only chunks permitted by allow_docs.
pub fn (r &Retriever) search(ctx &bctx.Context, query string, k int, allow_docs &bitset.Bitmap) !RetrievalResult {
	_ = r
	_ = ctx
	_ = query
	_ = k
	_ = allow_docs
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// search_with_rerank executes pre-filter-authorized hybrid search followed by versioned reranking.
pub fn (r &Retriever) search_with_rerank(ctx &bctx.Context, query string, k int, allow_docs &bitset.Bitmap, reranker RerankerRef) !RetrievalResult {
	_ = r
	_ = ctx
	_ = query
	_ = k
	_ = allow_docs
	_ = reranker
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases Retriever indices and chunk metadata idempotently under -gc none.
pub fn (mut r Retriever) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.ft_index.destroy()
	r.vec_index.destroy()
	r.chunks = []StoredChunk{}
}
