# Ownership, Lifetime, and Concurrency — `radoxv/ai`

`radoxv/ai` supports both V default GC and `-gc none` with **0 ASan/LSan/UBSan
leaks** across all unit tests, law tests, external probes, and examples.

## 1. Single Ownership & Idempotent `destroy()`

- Every heap-owning struct exposes `pub fn (mut x T) destroy()` which frees
  exclusively owned buffers, strings, tensors, and handles, zeroes internal
  pointers/lengths, and is safe to call repeatedly (idempotent).
- Borrowed views (`ai.UntrustedText` borrowed literals, `inference.TensorInput`
  wrapping `tensor.TensorView[f64]`, `runs.RecordedResultView`,
  `skills.SkillSpecView`) never free caller-owned storage.
- Shallow copies of owning structs must not be destroyed twice. Callers transfer
  ownership or construct independent copies via explicit `clone()`.

## 2. Module-Specific Lifetime Contracts

- **`ai.models`:** `ModelRegistry` owns deep-cloned manifests and `ModelRef`s;
  calling `registry.destroy()` invalidates any borrowed views obtained from the
  registry. `ModelRef` returned by value from `admit` / `find` owns cloned
  strings and must be destroyed if owned (or `destroy()` is idempotent).
- **`ai.tokenizer`:** `Tokenizer` owns its vocabulary tables and compact radix trie (`trie_nodes`, `trie_edges`); `OffsetMap` and `StreamDecoder` own their internal buffers and must be destroyed by the caller.
- **`ai.inference`:** `TensorInput` borrows a `tensor.TensorView[f64]`. The
  caller must keep the backing `tensor.Tensor[f64]` alive for the duration of
  `session.run*`. `TensorOutput` owns its output `tensor.Tensor[f64]` and, when
  created via `run_owned` or `run_timed`, its single-owner `base.resources.Lease`
  (released idempotently in `TensorOutput.destroy()`).
- **`ai.generate`:** `Sampler` owns lazily allocated C-backed scratch buffers
  for top-k min-heap, introselect/introsort, and hybrid merge sort, freed
  idempotently in `Sampler.destroy()` (and by `TokenStream.destroy()`). Because
  this scratch storage is outside the GC heap, `Sampler.destroy()` is required
  under both default GC and `-gc none`; use `Sampler.clone()` for independent
  copies.
- **`ai.kvcache`:** `CacheLease` and `RadixLease` are generational
  single-release handles identifying `(cache_id, slot_handle, tenant_id)` (with
  `RadixLease` also enforcing a monotonic `u64` lease identity across slot
  generation wraparound). Releasing a lease through `release(mut lease)` unpins
  its blocks and invalidates the handle; double or cross-cache release fails
  closed with `err_stale_lease` / `err_store_mismatch`. If `RadixPrefixCache`
  is destroyed while a `RadixLease` handle is still held, call idempotent
  `lease.destroy()` to release its owned tenant string. `RadixPrefixCache` owns
  its flat token pool, edge/namespace tables, per-tenant eviction heaps, and
  lease slot map, releasing all storage idempotently in `destroy()`.
- **`ai.guard`:** `Guard` owns deep-cloned approval, permit, egress-rule, and
  receipt records freed idempotently in `destroy()`. `ApprovalToken` returned by
  `ApprovalIssuer.issue(req)` borrows `subject`/`action` views from `req` until
  registered; register the token via `Guard.register_approval` before destroying
  an owned `ApprovalRequest` (such as `AgentOutcome.pending_approval`). After
  registration, `Guard.is_approval_eligible`, `Guard.authorize`, and
  `ApprovalToken.matches_effect` never dereference borrowed string fields on the
  caller token handle.
- **`ai.serving`:** `ServingScheduler` acquires a `kvcache.CacheLease` on
  `admit` and unconditionally releases it on `complete_request`,
  `cancel_request`, or scheduler teardown.
- **`ai.retrieval`:** `Retriever` owns its embedded `search.fulltext.Index`,
  `search.vector.FlatIndex`, and chunk metadata store; `RetrievalResult` owns
  the returned `Citation` list and must be destroyed by the caller.
- **`ai.runs`:** `RunSession` owns its `storage.journal.Journal`,
  `state.ReceiptLedger`, and `base.resources.Budget`; call `close()` then
  `destroy()`. On crash/restart, `resume_run` reconstructs the receipt ledger
  from the persisted journal prefix without re-executing external effects.
- **`ai.tiny`:** `TensorArena` operates over a bounded
  `embedded.staticmem.MemoryRegion` + `StaticBuffer`. `evaluate_i8_into`
  performs zero dynamic heap allocations during inference and resets the arena
  deterministically between evaluations.

## 3. Concurrency Model

- **`ai.guard`:** `Guard` protects permit, approval, revocation, and audit state
  with an internal `sync.Mutex`; revocation takes effect atomically before any
  subsequent `verify_and_consume_permit` check.
- **All other stateful structures** (`ModelRegistry`, `KvCache`,
  `RadixPrefixCache`, `ServingScheduler`, `Retriever`, `RunSession`,
  `ToolRegistry`, `Agent`, `EdgeRouter`, `TinyRuntime`) are single-owner /
  externally synchronized by default unless explicitly documented otherwise.

## 4. `-gc none` Implementation Hygiene

- Pre-size arrays with `cap` and `unsafe { a.flags.set(.noslices) }` when
  appending dynamically.
- Never call `os.stat`, `os.mmap_open`, or `vlib/log`.
- Destroy owned `IError` values via `base.errors.destroy_error(err)` on every
  swallowed or remapped error path.
- Guard multi-step initialization with `mut ok := false; defer { if !ok { ... } }`
  so partial construction failures leak zero bytes.
