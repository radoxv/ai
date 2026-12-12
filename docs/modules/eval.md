# Module Specification — `ai.eval`

- **Catalog surface:** `ai.eval` (P1)
- **Layer:** 1 (`eval/`)
- **Error range:** `151000..151099`
- **Runtime imports:** `ai`, `base.clock`, `base.context as bctx`, `base.errors`, `base.resources`, `codec.json`, `inspect`, `kernels`, `kernels.stats`, `math`, `security.primitives`

## Responsibilities

Versioned evaluation datasets with train/test leakage detection, independent
oracle scoring, redacted execution traces, confidence-interval regression
gates, and pure-V `neutral` JSONL trial export compatible with
`plumbline/riskweir` (`ingest --adapter neutral`) with zero runtime dependency
on `plumbline`.

## Public API

- Honest boundary predicates: `depends_on_plumbline_runtime() == false`, `single_trial_is_statistical_proof() == false`
- `DatasetSplit`, `MetricKind`, `JudgeKind`, `RegressionVerdict`
- `Example` (`validate() !`), `Dataset` (`new_dataset`, `len`, `at`, `digest`, `destroy`), `check_no_split_leakage(train_ds &Dataset, eval_ds &Dataset) !`
- `ScoreFn`, `ScorerRef` (`validate() !`), `TraceRecord` (redacted, `secrets_redacted == true`), `RegressionPolicy` (`validate() !`), `EvalReport` (`destroy`)
- `run_suite(ctx &bctx.Context, ds &Dataset, outputs []string, scorer ScorerRef, policy RegressionPolicy, redaction errors.RedactionPolicy) !EvalReport`
- **Riskweir `neutral` JSONL export:**
  - `RiskweirAttestationStatus` (`.unset`, `.attested_iid`, `.unattested`, `.correlated`, `.mixed`)
  - `RiskweirOutcome` (`.unset`, `.pass_zero`, `.fail_one`, `.unobservable`) — matches Riskweir Bernoulli convention (`0` = success, `1` = failure, `null` = unobservable)
  - `RiskweirSeedKind`, `RiskweirSeed` (`int_seed`, `str_seed`, `validate() !`)
  - `RiskweirLineage` (`validate() !` — exact 12 Riskweir keys including `generation_config_json` object bytes + `build_generation_config_json` helper)
  - `RiskweirAttestation` (`validate() !`), `RiskweirTrial` (`validate() !`), `RiskweirPolicyMeta` (`validate() !` — preregistered `rule_id`, `alpha`, `null_threshold`, `alternative_q`, optional `max_trials`)
  - `export_riskweir_neutral_jsonl_into(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, mut dst []u8, limits json.JsonLimits) !int`
  - `export_riskweir_neutral_jsonl(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, limits json.JsonLimits) ![]u8`

## Invariants & Ownership

- `check_no_split_leakage` fails closed (`err_data_leakage`) if any `unit_id` or `content_digest` appears in both training and evaluation splits.
- `export_riskweir_neutral_jsonl` never fabricates seeds, digests, timestamps, or attestations; duplicate `unit_id` or `attempt_id` within a batch and invalid UTC RFC3339 `Z` timestamps fail closed.
- Traces redact secrets via `base.errors.RedactionPolicy`; raw secret values never enter `TraceRecord`.
