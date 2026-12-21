# Module Specification — `ai.eval`

- **Catalog surface:** `ai.eval` (P1)
- **Layer:** 1 (`eval/`)
- **Error range:** `151000..151099`
- **Runtime imports:** `ai`, `base.clock`, `base.context as bctx`, `base.errors`, `base.resources`, `codec.json`, `codec.text`, `inspect`, `kernels`, `kernels.stats`, `math`, `security.primitives`

## Responsibilities

Versioned evaluation datasets with train/test leakage detection, independent
oracle scoring, redacted execution traces, confidence-interval regression
gates, sequence WER/CER distance metrics with explicit normalization and
micro-averaged corpus aggregation, and pure-V `neutral` JSONL trial export
compatible with `plumbline/riskweir` (`ingest --adapter neutral`) with zero
runtime dependency on `plumbline`.

## Public API

- Honest boundary predicates: `depends_on_plumbline_runtime() == false`, `single_trial_is_statistical_proof() == false`
- `DatasetSplit`, `MetricKind` (includes `.wer`, `.cer`), `JudgeKind`, `RegressionVerdict`
- `Example` (`validate() !`), `Dataset` (`new_dataset`, `len`, `at`, `digest`, `destroy`), `check_no_split_leakage(train_ds &Dataset, eval_ds &Dataset) !`, `check_disjoint_splits(left &Dataset, right &Dataset) !`
- `ScoreFn`, `ScorerRef` (`validate() !`), `TraceRecord` (redacted, `secrets_redacted == true`), `RegressionPolicy` (`validate() !`), `EvalReport` (`destroy`)
- `run_suite(ctx &bctx.Context, ds &Dataset, outputs []string, scorer ScorerRef, policy RegressionPolicy, redaction errors.RedactionPolicy) !EvalReport`
- **WER / CER sequence metrics (`eval/error_rate.v`):**
  - `TextNormMode` (`.unset`, `.none`, `.ascii_lower`, `.nfc`, `.nfc_ascii_lower`)
  - `WordSplitMode` (`.unset`, `.ascii_whitespace`, `.unicode_whitespace`), `CharUnitMode` (`.unset`, `.codepoints`, `.graphemes`)
  - `EmptyRefPolicy` (`.unset`, `.reject`, `.zero_if_both_empty_else_reject`, `.zero_if_both_empty_else_one`)
  - `WerConfig` (`validate() !`), `CerConfig` (`validate() !`), `EditCounts`, `ErrorRateResult`, `CorpusErrorRateResult`
  - `CorpusErrorRate` (`new_corpus_error_rate`, `is_valid`, `pair_count`, `total_edits`, `total_ref_units`, `total_hyp_units`, `add_counts`, `add_wer`, `add_cer`, `rate`, `result`, `destroy`)
  - `sequence_edit_counts`, `compute_wer`, `compute_cer`, `compute_corpus_wer`, `compute_corpus_cer`
- **Riskweir `neutral` JSONL export:**
  - `RiskweirAttestationStatus` (`.unset`, `.attested_iid`, `.unattested`, `.correlated`, `.mixed`)
  - `RiskweirOutcome` (`.unset`, `.pass_zero`, `.fail_one`, `.unobservable`) — matches Riskweir Bernoulli convention (`0` = success, `1` = failure, `null` = unobservable)
  - `RiskweirSeedKind`, `RiskweirSeed` (`int_seed`, `str_seed`, `validate() !`)
  - `RiskweirLineage` (`validate() !` — exact 12 Riskweir keys including `generation_config_json` object bytes + `build_generation_config_json` helper)
  - `RiskweirAttestation` (`validate() !`), `RiskweirTrial` (`validate() !`), `RiskweirPolicyMeta` (`validate() !` — preregistered `rule_id`, `alpha`, `null_threshold`, `alternative_q`, optional `max_trials`)
  - `export_riskweir_neutral_jsonl_into(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, mut dst []u8, limits json.JsonLimits) !int`
  - `export_riskweir_neutral_jsonl(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, limits json.JsonLimits) ![]u8`

## Invariants & Ownership

- `check_no_split_leakage` fails closed (`err_data_leakage`) if any `unit_id` or `content_digest` appears in both training and evaluation splits. `check_disjoint_splits` applies the same overlap checks to any pair of distinct splits, in either order (e.g. validation and holdout).
- `compute_wer` / `compute_cer` use `O(min(m, n))` single-row `(cost, S, D, I)` DP with deterministic `(cost, del, ins, sub)` tie-breaking, explicit `codec.text.UnicodeProfile` NFC/grapheme segmentation (`nfc_ascii_lower` applies canonical-equivalence-preserving `NFD -> ascii_lower -> NFC`, enforcing `max_combining_run = 128` via `err_limit_exceeded`), strictly finite empty-reference policies (`.unset` fails closed even on non-empty corpora; never `+Inf` or `NaN`), and micro-averaged corpus ratios (`total_edits / total_ref_units`).
- `export_riskweir_neutral_jsonl` never fabricates seeds, digests, timestamps, or attestations; duplicate `unit_id` or `attempt_id` within a batch and invalid UTC RFC3339 `Z` timestamps fail closed.
- Traces redact secrets via `base.errors.RedactionPolicy`; raw secret values never enter `TraceRecord`.
