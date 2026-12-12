// Module eval implements versioned evaluation datasets with train/test leakage
// guards, independent oracle scoring, redacted traces, statistical regression
// evaluation, and pure-V plumbline/riskweir neutral JSONL trial export.
module eval

import ai
import base.context as bctx
import base.errors
import codec.json
import inspect

// Local stable error codes for module ai.eval (151000..151099).
pub const err_invalid_config = 151001
pub const err_uninitialized = 151002
pub const err_invalid_input = 151003
pub const err_data_leakage = 151004
pub const err_duplicate_id = 151005
pub const err_invalid_digest = 151006
pub const err_invalid_timestamp = 151007
pub const err_nan_or_inf = 151008
pub const err_buffer_too_small = 151009
pub const err_limit_exceeded = 151010
pub const err_out_of_bounds = 151011
pub const err_invalid_context = 151012
pub const err_canceled = 151013
pub const err_deadline_exceeded = 151014
pub const err_not_implemented = 151099

// DatasetSplit partitions training data strictly from evaluation/holdout splits.
// Zero value .unset fails closed.
pub enum DatasetSplit {
	unset
	train
	validation
	test
	holdout
	golden
}

// MetricKind identifies the declared unit and definition of an evaluation metric.
// Zero value .unset fails closed.
pub enum MetricKind {
	unset
	exact_match
	binary_pass
	precision_at_k
	recall_at_k
	latency_ms
	token_cost
}

// JudgeKind discloses whether evaluation uses a deterministic oracle or a biased model judge.
// Zero value .unset fails closed.
pub enum JudgeKind {
	unset
	deterministic_oracle
	model_judge_biased
}

// RegressionVerdict classifies the outcome of comparing evaluated pass rate against policy.
// Zero value .unset fails closed.
pub enum RegressionVerdict {
	unset
	passed
	regressed
	inconclusive_sample_size
}

// RiskweirAttestationStatus matches plumbline/riskweir protocol_attestation.status enum.
// Zero value .unset fails closed.
pub enum RiskweirAttestationStatus {
	unset
	attested_iid
	unattested
	correlated
	mixed
}

// RiskweirOutcome follows Riskweir's Bernoulli convention: 0=success, 1=failure, null=unobservable.
// Zero value .unset fails closed.
pub enum RiskweirOutcome {
	unset
	pass_zero
	fail_one
	unobservable
}

// Example defines one evaluation item with explicit expected output/rubric and provenance.
pub struct Example {
pub:
	unit_id       string
	input_text    string
	expected_text string
	rubric_id     string
	split         DatasetSplit
	source_id     string
}

// Dataset owns an immutable versioned split of Examples with a deterministic content digest.
pub struct Dataset {
pub:
	dataset_id string
	version    string
	split      DatasetSplit
mut:
	initialized bool
	digest_val  inspect.Digest
	examples    []Example
	item_hashes []inspect.Digest
}

// ScoreOutcome captures an independent oracle's binary outcome, numeric score, and cost.
pub struct ScoreOutcome {
pub:
	outcome             RiskweirOutcome
	unobservable_reason string
	score               f64
	token_cost          u64
}

// ScoreFn evaluates a model output against an Example without sharing SUT internals, honoring ctx.
pub type ScoreFn = fn (self voidptr, ctx &bctx.Context, ex Example, output string) !ScoreOutcome

// ScorerRef binds an independent evaluation oracle with explicit version and JudgeKind disclosure.
pub struct ScorerRef {
pub:
	self       voidptr = unsafe { nil }
	score_fn   ScoreFn = unsafe { nil }
	scorer_id  string
	version    string
	metric     MetricKind
	judge_kind JudgeKind
}

// TraceRecord stores a redacted per-example evaluation trace excluding raw secrets.
pub struct TraceRecord {
pub:
	unit_id          string
	outcome          RiskweirOutcome
	score            f64
	token_cost       u64
	scorer_id        string
	secrets_redacted bool
}

// RegressionPolicy configures minimum pass rate, regression tolerance, CI z-score, and alpha.
pub struct RegressionPolicy {
pub:
	min_pass_rate        f64
	baseline_pass_rate   f64
	max_regression_delta f64
	confidence_z         f64
	min_samples          int
	alpha                f64
}

// EvalReport summarizes pass rate, Wilson confidence interval, cost, verdict, and redacted traces.
pub struct EvalReport {
pub:
	dataset_id   string
	split        DatasetSplit
	judge_kind   JudgeKind
	total        int
	passed       int
	failed       int
	unobservable int
	pass_rate    f64
	ci_low       f64
	ci_high      f64
	mean_cost    f64
	verdict      RegressionVerdict
mut:
	initialized bool
	traces      []TraceRecord
}

// RiskweirSeedKind selects explicit integer or string seed representation for Riskweir schedules.
// Zero value .unset fails closed (preventing omitted seeds from collapsing to 0).
pub enum RiskweirSeedKind {
	unset
	int_seed
	str_seed
}

// RiskweirSeed represents an explicitly present Riskweir seed (integer or non-empty string).
pub struct RiskweirSeed {
pub:
	kind    RiskweirSeedKind
	int_val i64
	str_val string
}

// RiskweirLineage pins all 12 lineage keys required by plumbline/riskweir neutral ingest
// (including caller-supplied canonical JSON object bytes for generation_config).
pub struct RiskweirLineage {
pub:
	model_id               string
	model_digest           string
	prompt_id              string
	prompt_digest          string
	dataset_id             string
	dataset_digest         string
	split                  string
	runner_id              string
	runner_version         string
	scorer_id              string
	scorer_digest          string
	generation_config_json []u8
}

// RiskweirAttestation pins protocol_attestation fields for Riskweir neutral JSONL export.
// Empty attested_by encodes as JSON null (valid only when status != .attested_iid).
pub struct RiskweirAttestation {
pub:
	status           RiskweirAttestationStatus
	attested_by      string
	sampling_plan_id string
}

// RiskweirTrial holds one stochastic trial observation for Riskweir neutral JSONL export.
// Empty cluster_id and empty unobservable_reason encode as JSON null; emitted timestamp key is "recorded_at".
pub struct RiskweirTrial {
pub:
	attempt_id          string
	unit_id             string
	seed                RiskweirSeed
	cluster_id          string
	outcome             RiskweirOutcome
	unobservable_reason string
	recorded_at_utc     string
}

// RiskweirPolicyMeta validates preregistered sequential Bernoulli e-process policy parameters.
pub struct RiskweirPolicyMeta {
pub:
	family_id      string
	rule_id        string
	alpha          f64
	null_threshold f64
	alternative_q  f64
	has_max_trials bool
	max_trials     int
}

// depends_on_plumbline_runtime reports false: ai.eval is 100% pure V with zero plumbline dependency.
pub fn depends_on_plumbline_runtime() bool {
	return false
}

// single_trial_is_statistical_proof reports false: stochastic claims require adequate sample power.
pub fn single_trial_is_statistical_proof() bool {
	return false
}

// validate checks Example identifiers, input text, and non-unset split.
pub fn (e Example) validate() ! {
	_ = e
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// new_dataset constructs an immutable split Dataset rejecting duplicate unit_ids and split mismatches.
pub fn new_dataset(dataset_id string, version string, split DatasetSplit, examples []Example) !Dataset {
	_ = dataset_id
	_ = version
	_ = split
	_ = examples
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// is_valid reports whether Dataset is initialized.
pub fn (d &Dataset) is_valid() bool {
	return d.initialized
}

// len returns the number of Examples in Dataset.
pub fn (d &Dataset) len() int {
	return d.examples.len
}

// at returns the Example at index, or err_out_of_bounds.
pub fn (d &Dataset) at(index int) !Example {
	_ = d
	_ = index
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// digest returns the deterministic SHA-256 digest of Dataset.
pub fn (d &Dataset) digest() inspect.Digest {
	return d.digest_val
}

// destroy releases Dataset storage idempotently under -gc none.
pub fn (mut d Dataset) destroy() {
	if !d.initialized {
		return
	}
	d.initialized = false
	d.examples = []Example{}
	d.item_hashes = []inspect.Digest{}
}

// check_no_split_leakage fails closed with err_data_leakage if train_ds and eval_ds share unit_id or content.
pub fn check_no_split_leakage(train_ds &Dataset, eval_ds &Dataset) ! {
	_ = train_ds
	_ = eval_ds
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks ScorerRef function pointer, identifiers, metric, and judge_kind.
pub fn (s ScorerRef) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks RegressionPolicy thresholds, finite confidence_z, alpha in (0, 1), and min_samples.
pub fn (p RegressionPolicy) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// trace_count returns the number of redacted TraceRecords in EvalReport.
pub fn (r &EvalReport) trace_count() int {
	return r.traces.len
}

// trace_at returns the TraceRecord at index, or err_out_of_bounds.
pub fn (r &EvalReport) trace_at(index int) !TraceRecord {
	_ = r
	_ = index
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// destroy releases EvalReport trace storage idempotently under -gc none.
pub fn (mut r EvalReport) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	r.traces = []TraceRecord{}
}

// run_suite evaluates model outputs against ds using an independent ScorerRef and RegressionPolicy.
pub fn run_suite(ctx &bctx.Context, ds &Dataset, outputs []string, scorer ScorerRef, policy RegressionPolicy, redaction errors.RedactionPolicy) !EvalReport {
	_ = ctx
	_ = ds
	_ = outputs
	_ = scorer
	_ = policy
	_ = redaction
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// int_seed constructs a validated integer RiskweirSeed (including explicit 0).
pub fn int_seed(value i64) RiskweirSeed {
	return RiskweirSeed{
		kind:    .int_seed
		int_val: value
	}
}

// str_seed constructs a string RiskweirSeed (validated non-empty by RiskweirSeed.validate).
pub fn str_seed(value string) RiskweirSeed {
	return RiskweirSeed{
		kind:    .str_seed
		str_val: value
	}
}

// validate checks that RiskweirSeed is explicitly present (.int_seed or non-empty .str_seed).
pub fn (s RiskweirSeed) validate() ! {
	_ = s
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// build_generation_config_json encodes a canonical JSON object pinning quantization, temperature, and max_tokens.
pub fn build_generation_config_json(quant ai.QuantizationKind, temperature f64, max_tokens int, limits json.JsonLimits) ![]u8 {
	_ = quant
	_ = temperature
	_ = max_tokens
	_ = limits
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks all 12 RiskweirLineage fields, immutable sha256:/git: digests, and valid JSON object generation_config_json.
pub fn (l RiskweirLineage) validate() ! {
	_ = l
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks RiskweirAttestation status, sampling_plan_id, and attested_by rules.
pub fn (a RiskweirAttestation) validate() ! {
	_ = a
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks RiskweirTrial identifiers, outcome/unobservable_reason pairing, and UTC RFC3339 Z timestamp.
pub fn (t RiskweirTrial) validate() ! {
	_ = t
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// validate checks RiskweirPolicyMeta preregistered bounds: 0 < alternative_q < null_threshold < 1 and 0 < alpha < 1.
pub fn (p RiskweirPolicyMeta) validate() ! {
	_ = p
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// export_riskweir_neutral_jsonl_into writes Riskweir-compatible neutral JSONL rows into dst atomically.
pub fn export_riskweir_neutral_jsonl_into(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, mut dst []u8, limits json.JsonLimits) !int {
	_ = trials
	_ = lineage
	_ = attest
	_ = dst
	_ = limits
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}

// export_riskweir_neutral_jsonl encodes trials into an owned Riskweir-compatible neutral JSONL byte buffer.
pub fn export_riskweir_neutral_jsonl(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, limits json.JsonLimits) ![]u8 {
	_ = trials
	_ = lineage
	_ = attest
	_ = limits
	return errors.new_literal(err_not_implemented, .unsupported, 'not implemented')
}
