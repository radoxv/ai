# Changelog

All notable changes to `radoxv/ai` are documented in this file.
Release timestamps live in Git tags and GitHub Releases.

## [Unreleased]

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
