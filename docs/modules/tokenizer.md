# Module Specification — `ai.tokenizer`

- **Catalog surface:** `ai.tokenizer` (P2)
- **Layer:** 1 (`tokenizer/`)
- **Error range:** `150200..150299`
- **Runtime imports:** `ai`, `base.errors`, `codec.text`, `inspect`, `memory`, `security.primitives`

## Responsibilities

Model-compatible tokenization and detokenization with collision-checked special
tokens, explicit byte-vs-codepoint offset maps, and streaming partial-UTF-8
detokenization.

## Public API

- `TokenId = u32`
- `OffsetUnit` (`.unset`, `.bytes`, `.codepoints`), `UnknownTokenPolicy` (`.unset`, `.reject`, `.map_to_unk`, `.byte_fallback`), `SpecialTokenKind`
- `SpecialTokenSpec` (`validate() !`), `TokenSpan`, `OffsetMap` (`len`, `at`, `unit`, `destroy`)
- `TokenizerConfig` (`validate() !`)
- `Tokenizer` (`new_tokenizer`, `vocab_size`, `vocab_digest`, `token_bytes_into`, `encode`, `encode_with_offsets`, `decode`, `decode_into`, `special_token_id`, `destroy`)
- `StreamDecoder` (`new_stream_decoder`, `push_token`, `finalize`, `reset`, `destroy`)

## Invariants & Ownership

- Special token IDs and texts are verified collision-free against each other and the base vocabulary at construction time using expected-O(1) hash-table validation (non-adversarial vocabularies; vocabulary cardinality capped at `2^28`).
- `encode` / `encode_with_offsets` perform longest-match tokenization via a compact BFS-contiguous path-compressed flat radix trie owned by `Tokenizer` and freed idempotently in `destroy()`.
- Input text is validated as well-formed UTF-8 via `codec.text.view` and bounded by `max_input_bytes` / `max_output_tokens`.
- `OffsetMap` records explicit `OffsetUnit` (`.bytes` or `.codepoints`); never mixes units.
- `StreamDecoder` buffers incomplete multi-byte UTF-8 sequences across token chunks and emits complete valid UTF-8; trailing truncated UTF-8 fails closed on `finalize()`.
- `Tokenizer`, `OffsetMap`, and `StreamDecoder` own their allocations and expose idempotent `destroy()`.
