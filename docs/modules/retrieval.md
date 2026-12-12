# Module Specification — `ai.retrieval`

- **Catalog surface:** `ai.retrieval` (P2)
- **Layer:** 1 (`retrieval/`)
- **Error range:** `150900..150999`
- **Runtime imports:** `ai`, `base.context as bctx`, `base.errors`, `collections.bitset`, `inspect`, `math`, `search`, `search.analyzer`, `search.fulltext`, `search.vector`, `security.primitives`

## Responsibilities

Hybrid lexical + dense retrieval, optional versioned reranking, pre-retrieval
access filtering, verifiable source/span citations, and Recall@K / nDCG@K
evaluation over `radoxv/search`.

## Public API

- `EmbedFn`, `EmbedderRef` (`validate() !`)
- `HashEmbedder` (deterministic pure-V reference embedder; `new_hash_embedder`, `hash_embedder_ref`)
- `RerankFn`, `RerankerRef` (`validate() !`)
- `ChunkSpec` (`validate() !`), `Citation` (carries `ai.ProvenanceTag` with `.retrieved_document`!)
- `RetrieverConfig` (`validate() !`)
- `RetrievalEvalReport`, `RetrievalResult` (`len`, `at`, `evaluate_against(relevant_doc_ids []u32, k int) !RetrievalEvalReport`, `destroy`)
- `Retriever` (`new_retriever`, `add_chunk`, `search(ctx &bctx.Context, query string, k int, allow_docs &bitset.Bitmap) !RetrievalResult`, `search_with_rerank`, `len`, `destroy`)

## Invariants & Ownership

- **Mandatory pre-retrieval authorization:** `allow_docs` is unconditionally required; nil or uninitialized bitmaps fail closed, and authorized `doc_id`s are mapped to internal chunk slot IDs **before** lexical search, vector search, fusion, or reranking.
- Every returned `Citation` preserves exact `(doc_id, chunk_id, source_uri, byte_start, byte_end, content_digest)` and tags its payload as untrusted `.retrieved_document`.
- `Retriever` and `RetrievalResult` own their internal indices and citations with idempotent `destroy()`.
