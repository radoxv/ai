# Changelog

All notable changes to `radoxv/ai` are documented in this file.
Release timestamps live in Git tags and GitHub Releases.

## [Unreleased]

- Add a fail-closed Linux CI gate requiring 55% line coverage per executable library source file.

## 0.3.2

- Decode tokens directly into non-overlapping caller buffers, remove inference scratch-wrapper allocation, and update vlint, DRIFT, and shared CI pins.

## 0.3.1
- **Hardening & fail-closed bug fixes across modules (zero `.drift/` contract drift, 0 ASan/LSan/UBSan/TSan issues under `-gc none`):**
  - **`ai.agents` / `ai.toolcall` / `ai.guard`:** Fail closed when replaying `.failed` `.request_tool` steps instead of treating them as succeeded; bind `approval_required` pauses to the registered tool's declared `effect_kind` and `required_right` via `ToolRegistry.effect_kind_of` / `required_right_of`; select eligible unconsumed, unexpired approvals via `Guard.is_approval_eligible` (supporting repeated identical-effect steps on resume and avoiding borrowed-string use-after-free when `AgentOutcome.destroy()` runs after `Guard.register_approval`); verify caller-supplied approval digest alongside Guard-owned records in `Guard.authorize`; add `ApprovalToken.matches_effect`; enforce `ApprovalIssuerConfig.max_approvals` in `ApprovalIssuer.issue`.
  - **`ai.generate`:** Compute `TokenStream.next_masked` `logprob` over allowed tokens only (preventing `-Inf` from extreme masked-out logits), reject non-finite logprobs fail-closed, release unconsumed budget leases on every non-emitting exit (provider/sampler/decode/overflow errors as well as EOS, `stop_token_ids`, and `stop_sequences`), and make `emitted_text` buffer growth fail closed on overflow.
  - **`ai.serving` / `ai.kvcache`:** Add read-only `KvCache.can_acquire_after_releasing` preflight so `.shed_lowest_priority` admission is strictly atomic when `KvCache.acquire` cannot succeed (zero queue, `canceled_total`, lease, or KV-cache stat mutation), and fail closed with `err_nan_or_inf` on cumulative `total_joules` overflow.
  - **`ai.structured`:** Enforce RFC 8259 leading-zero number, string escape, and UTF-16 surrogate-pair rules in incremental `ConstrainedDecoder` prefix scanning (`allowed_next_mask_into` and `advance`).
  - **`ai.retrieval`:** Fix signed-integer overflow in `k * 2` rerank fetch sizing, guard `rerank_cost` against `u64` wraparound before invoking `rerank_fn`, bound `evaluate_against` deduplication capacity to `min(k, citations.len)`, and destroy rollback errors under `-gc none`.
  - **`ai.runs`:** Enforce `max_steps`, `max_payload_bytes`, safe identifiers, tenant isolation, and uncertain-step kind/digest/accounting/provenance consistency (preserving optional uninitialized digest round-trips) during journal replay, and destroy error values on budget-rollback paths.
  - **`ai.multimodal` / `ai.tiny` / `ai.world` / `ai.vla` / `ai.tokenizer`:** Reject non-finite normalized image pixels and fractional audio-duration limit bypasses in `ai.multimodal`; fail closed on non-finite `estimated_energy_uj` in `ai.tiny` and cumulative rollout metric overflow in `ai.world`; validate `expected_domain != .unset` before invoking VLA providers in `ai.vla`; guard `StreamDecoder.push_token` against nil `*Tokenizer` dereference and apply a safe decoded-byte allocation ceiling in `ai.tokenizer`.

## 0.3.0

- **`ai.kvcache` (opt-in block-level radix prefix KV-cache):**
  - Add `kvcache/radix.v` implementing `RadixPrefixCache`, `RadixPrefixScope`,
    `RadixPrefixCacheConfig`, `RadixPrefixMatch`, `RadixLease`,
    `RadixPrefixCacheStats`, and `KvBlockSpec.equals` for contiguous
    multi-block token prefix indexing over a flat token pool and open-addressed
    edge hash table with backward-shift deletion and exact token-by-token
    verification (zero hash-only false hits).
  - Enforce strict multi-tenant namespace and eviction isolation: a tenant can
    never hit or evict another tenant's prefix blocks, and domain isolation
    covers `(tenant_id, model_digest, tokenizer_digest, quantization,
    block_spec)`.
  - Enforce explicit two-phase `acquire` / `publish` lifecycle (excluding
    unpublished and incomplete trailing blocks `< block_tokens` from prefix
    reuse), prefix pin monotonicity (`parent.pin_count >= child.pin_count`),
    deterministic per-tenant indexed min-heap `.lru` / `.fifo` leaf eviction,
    atomic fail-closed preflight across all rejection paths, monotonic `u64`
    lease identity on single-release `RadixLease` handles with idempotent
    `RadixLease.destroy()`, per-cache keyed hashing, and idempotent
    `RadixPrefixCache.destroy()` with zero ASan/LSan/UBSan leaks under `-gc none`.
- **`ai.generate` (adaptive introselect + prefix introsort top-k fast path):**
  - Add an adaptive third internal stochastic top-k path in `Sampler`
    (`512 <= top_k < allowed_count`) using Hoare median-of-3 introselect and
    in-place prefix introsort (with worst-case heapsort fallback) over `O(V)`
    primary scratch buffers only (half the scratch footprint of full merge sort,
    trading `O(k)` min-heap scratch for `O(V)` primary buffers once
    `top_k >= 512`), while retaining the `O(k)` min-heap for `top_k < 512` and
    bottom-up hybrid merge sort for full-vocabulary sorting, preserving 100%
    bit-exact normalized probability ordering, tie-breaking, and PRNG cadence.
  - Reject both positive and negative scaled-logit overflows (`!math.is_finite(logit / temperature)`)
    fail-closed with `err_nan_or_inf` across all stochastic sampling paths
    without advancing PRNG state.
- **Contracts & documentation:**
  - Expand `ai-kvcache` DRIFT contract (`kvcache/kvcache.v`, `kvcache/radix.v`,
    6 new cases; 173 cases total across 22 contracts) with bound `-gc none`
    bridge tests.

## 0.2.0

- **`ai.inference` (single-owner output lease & zero-clone finite scan):**
  - Add `Session.run_owned` and `TensorOutput.reserved_bytes()` carrying a
    single-owner `base.resources.Lease` sized to logical `numel * 8` bytes (via
    `tensor.zeros`, never double-charged with `tensor.zeros_with_budget`),
    holding both byte quota and an active budget lease slot until idempotent
    `TensorOutput.destroy()`, with atomic rollback on allocation or provider
    failure.
  - Add `inference/finite_scan.v` performing zero-clone finiteness verification
    across rank-0 scalars, empty dimensions, transposed 3D/4D+ views,
    negative-stride flipped views, and zero-stride broadcast views with periodic
    cooperative `base.context.Context` checks.
- **`ai.inference` (clamped deadlines & precision/dtype negotiation):**
  - Add `inference/timed.v` (`Session.run_timed`, `Session.run_into_timed`)
    built over `base.context.with_timeout` with checked `timeout_ms` duration
    overflow validation and explicit `ContextOptions` / child-slot / timeout
    error mapping.
  - Enforce CPU residency (`opts.device.is_cpu()`), input/output `f64` `dtype`,
    explicit `order`, and `precision` compatibility before allocation/provider
    dispatch across all `Session.run*` entrypoints (`err_dtype_mismatch =
    150706`), add cooperative checks in `LinearModelProvider`, and recheck `ctx`
    immediately before provider dispatch and as the pre-commit boundary before
    `copy_into` or return (`err_deadline_exceeded = 150712`).
- **`ai.generate` (bounded top-k min-heap & hybrid merge sort):**
  - Replace the `O(V^2)` insertion sort in `Sampler` with a bounded `O(k)`
    min-heap (`O(V log k + k log k)`) for `.temperature_top_k` /
    `.temperature_top_k_top_p` and a bottom-up hybrid merge sort (cutoff 20)
    with reusable C-backed scratch buffers for full-vocabulary sorting,
    preserving 100% bit-exact normalized probability ordering, tie-breaking, and
    PRNG state. Add `Sampler.clone()` for independent copies and roll back
    step leases on sampler failure in `TokenStream.next*`. Because `Sampler`
    owns C-backed scratch storage, `Sampler.destroy()` (or `TokenStream.destroy()`)
    is required under both default GC and `-gc none`, and shallow copies must
    not be destroyed independently.
- **`ai.tokenizer` (compact radix trie & fast constructor validation):**
  - Replace the `O(|input| * |vocab|)` linear scan in `encode` /
    `encode_with_offsets` and `O(|vocab|^2)` duplicate checks in `new_tokenizer`
    with expected-`O(1)` hash-table validation (non-adversarial vocabularies;
    cardinality capped at `2^28`) and a BFS-contiguous path-compressed flat
    radix trie, preserving exact longest-match semantics, special-token
    handling, byte/codepoint offsets, and constructor error precedence under
    `-gc none`.
- **`ai.eval` (WER & CER sequence distance metrics):**
  - Add `eval/error_rate.v` (`WerConfig`, `CerConfig`, `TextNormMode`,
    `WordSplitMode`, `CharUnitMode`, `EmptyRefPolicy`, `EditCounts`,
    `ErrorRateResult`, `CorpusErrorRate`, `CorpusErrorRateResult`,
    `sequence_edit_counts`, `compute_wer`, `compute_cer`, `compute_corpus_wer`,
    `compute_corpus_cer`, and `MetricKind.wer` / `MetricKind.cer`) using
    `O(min(m, n))` single-row `(cost, S, D, I)` DP, canonical-equivalence-preserving
    `NFD -> ascii_lower -> NFC` normalization (`max_combining_run = 128`),
    explicit `codec.text` UAX #29 grapheme segmentation, finite empty-reference
    policies, and micro-averaged corpus scoring.
- **CI, release, and contracts:**
  - Refresh dependency pins in `.github/workflows/ci.yml` and enable
    `attach_drift_evidence: true` in `.github/workflows/release.yml`.
  - Expand `ai-inference` and `ai-eval` DRIFT contracts (`inference/*.v` and
    `eval/*.v`, 9 new cases) with bound `-gc none` bridge tests.

## 0.1.3

- Fix `ai.agents` sandbox step finalization in `agents/agents.v`: exhaustively
  match `report.outcome` over all `sandbox.ExitOutcome` variants so only
  `.exited_ok` finalizes `.succeeded`, while `.exited_error`, `.killed_timeout`,
  `.killed_oom`, `.killed_fuel`, `.canceled`, `.provider_fault`, and `.unset`
  finalize `.failed` with empty payload, record a failed guard receipt, return
  structured `base.errors` errors fail-closed (including on replay of failed
  sandbox steps), and clean up cleanly under `-gc none` LSan.
- Add regression tests in `agents/agents_test.v` covering all `sandbox.ExitOutcome`
  variants, journal step state and error codes, guard receipts, and durable
  replay of failed sandbox steps.

## 0.1.2

- Replace all three O(N^2) duplicate/leakage scans in `ai.eval` (`new_dataset`,
  `check_no_split_leakage`, and `encode_riskweir_jsonl_bytes`) with bounded,
  deterministic, zero-copy open-addressing `[]int` index tables (0 leaks under
  `-gc none` LSan) and pre-sized checked `hash_buf` / JSONL output capacity.
- Add regression tests covering large-batch leakage detection, duplicate
  `unit_id`/`attempt_id` rejection, and `-gc none` LSan cleanliness.

## 0.1.1

- Fix `ai.eval.run_suite` `u64` cost accumulation wrap by computing `mean_cost`
  with an exact quotient+remainder accumulator and single-rounded IEEE-754
  conversion over the full `u64` domain (e.g. `[max_u64, 1]` yields exact
  `2^63` instead of `0.0`, and `[2^53+1, 2^53+2]` rounds to `2^53+2` without
  double rounding).
- Fix Wilson score confidence interval overflow and cancellation in
  `ai.eval.run_suite` across all finite `confidence_z > 0` (including `1e200`,
  `1e155`, `p = 0`, and `p = 1`) via scaled boundary formulas and Citardauq
  rationalization.
- Add regression tests covering `u64` cost extremes and tie rounding, Wilson
  numeric oracles on both branches and extreme `confidence_z` bounds, and
  mid-suite error-path `-gc none` LSan cleanup.
- Replace literal version pin in `ai-core` DRIFT contract with dynamic `v.mod`
  parity verification bound to `v.mod` (owner-approved) and align shared
  CI/release workflow and dependency pins to `radoxv/.github` `v1.0.4`.

## 0.1.0

- Implement 22 acyclic AI modules covering all 21 Phase-06 V6 catalog surfaces
  (`ai`, `ai.models`, `ai.tokenizer`, `ai.kvcache`, `ai.guard`, `ai.multimodal`,
  `ai.structured`, `ai.inference`, `ai.generate`, `ai.retrieval`, `ai.eval`,
  `ai.toolcall`, `ai.runs`, `ai.training`, `ai.embodied`, `ai.serving`,
  `ai.skills`, `ai.agents`, `ai.edge`, `ai.tiny`, `ai.vla`, `ai.world`) with
  disjoint error codes in `150000..154999`.
- Rename catalog surfaces `ai.cache` → `ai.kvcache` (avoids `vlib/cache`
  shadowing) and `ai.tools` → `ai.toolcall` (avoids repository `tools/`
  collision).
- Dogfood lower-layer `radoxv/*` types directly across the Phase-06 DAG without
  duplicating error, context, budget, JSON/schema/text, search, security,
  journal, receipt, media, tensor, compute, static-memory, or autodiff
  primitives.
- Add pure-V `plumbline/riskweir` `neutral` JSONL trial export in `ai.eval`
  (binary outcome, explicit seed, 12-key lineage with canonical `generation_config`,
  protocol attestation, and `RiskweirPolicyMeta` validation) with zero runtime
  dependency on `plumbline`.
- Verify 0 ASan/LSan/UBSan leaks under `-gc none`, 0 `vlint` diagnostics,
  external `VMODULES` probe (`make ext-probe`), Windows cross-check, and 22
  DRIFT behavioural contracts (`ai-api@1`).

## [Unreleased]

- **`ai.runs`:** add `open_run_readonly(ctx, run_id, cfg)` backed by `storage.journal.open_file_readonly` (requires `cfg.journal_cfg.recovery == .strict_fail`, rejecting `.truncate_corrupt_tail` with `err_invalid_config`; fails closed on `ENOENT` with `err_not_found`, empty/corrupt journals, and all mutations `reserve_step`/`finalize_step`/`reconcile_step`/`record_step`/`checkpoint` with `err_read_only`), and add `RunSession.lookup_recorded_owned(idempotency_key)` returning an owned deep-copied `RecordedResult` (with `.view()` and idempotent `.destroy()`) that outlives its `RunSession` under `-gc none`.
- **DRIFT:** Bind identifier delimiters, SPDX admission, and arbitrary disjoint-split checks to DRIFT.

- **`ai`:** reject `<`, `>`, and `|` in identifiers to keep prompt delimiters out of IDs.
- **`ai.models`:** add an optional exact SPDX ID allowlist, validate printable ASCII license IDs, and document the pinned-descriptor requirement for precomputed digests.
- **`ai.eval`:** add `check_disjoint_splits` for leakage checks between any distinct splits.


- **Tooling (`vlint.toml`):** enable `vlint 0.3.6` rules `mem-spawn-stack-addr-leak = "error"` (`vlang/v#35004`) and `mem-uninit-voidptr-hazard = "warn"` (76/76 rules).
- **CI (`v_deps`):** sync pinned dependency refs to v0.2.2 (storage), v0.4.2 (bench), v0.4.0 (inspect).
