// Module eval implements versioned evaluation datasets with train/test leakage
// guards, independent oracle scoring, redacted traces, statistical regression
// evaluation, and pure-V plumbline/riskweir neutral JSONL trial export.
module eval

import ai
import base.clock
import base.context as bctx
import base.errors
import codec.json
import inspect
import math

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
	wer
	cer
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

fn clone_str(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn digests_equal(a inspect.Digest, b inspect.Digest) bool {
	if !a.is_valid() || !b.is_valid() {
		return false
	}
	ab := a.bytes()
	bb := b.bytes()
	for i in 0 .. 32 {
		if ab[i] != bb[i] {
			return false
		}
	}
	return true
}

fn is_lower_hex(b u8) bool {
	return (b >= `0` && b <= `9`) || (b >= `a` && b <= `f`)
}

fn is_valid_pinned_digest(s string) bool {
	if s.starts_with('sha256:') {
		if s.len != 71 {
			return false
		}
		for i in 7 .. 71 {
			if !is_lower_hex(s[i]) {
				return false
			}
		}
		return true
	}
	if s.starts_with('git:') {
		if s.len != 44 {
			return false
		}
		for i in 4 .. 44 {
			if !is_lower_hex(s[i]) {
				return false
			}
		}
		return true
	}
	return false
}

fn fnv1a_64_str(s string) u64 {
	mut h := u64(14695981039346656037)
	for i := 0; i < s.len; i++ {
		h ^= u64(s[i])
		h *= u64(1099511628211)
	}
	return h
}

fn digest_hash_u64(d inspect.Digest) u64 {
	b := d.bytes()
	return u64(b[0]) | (u64(b[1]) << 8) | (u64(b[2]) << 16) | (u64(b[3]) << 24) | (u64(b[4]) << 32) | (u64(b[5]) << 40) | (u64(b[6]) << 48) | (u64(b[7]) << 56)
}

fn index_table_cap(n int) !int {
	if n < 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'negative index size')
	}
	// Keep load factor <= 0.5 with power-of-two capacity bounded well below 32-bit int max.
	max_items := 1 << 28
	if n > max_items {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'index cardinality exceeds limit')
	}
	mut cap := 4
	need := u64(n) * 2
	for u64(cap) < need {
		cap <<= 1
	}
	return cap
}

fn checked_add_len(acc int, delta int) !int {
	if delta < 0 || acc < 0 || acc > max_int - delta {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'buffer length overflow')
	}
	return acc + delta
}

fn append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
}

fn append_len_str(mut buf []u8, s string) {
	append_u32_le(mut buf, u32(s.len))
	for b in s {
		buf << b
	}
}

// validate checks Example identifiers, input text, and non-unset split.
pub fn (e Example) validate() ! {
	if e.unit_id == '' || e.input_text == '' || e.split == .unset {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid example')
	}
}

// new_dataset constructs an immutable split Dataset rejecting duplicate unit_ids and split mismatches.
pub fn new_dataset(dataset_id string, version string, split DatasetSplit, examples []Example) !Dataset {
	if !ai.is_safe_id(dataset_id) || version == '' || split == .unset || examples.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid dataset arguments')
	}
	slot_cap := index_table_cap(examples.len)!
	mask := u64(slot_cap - 1)
	mut unit_slots := []int{len: slot_cap, cap: slot_cap}
	unsafe { unit_slots.flags.set(.noslices) }
	defer {
		unsafe { unit_slots.free() }
	}
	// Pass 1: index first occurrence of every unit_id and record the smallest
	// first-occurrence index that has a later duplicate, preserving exact
	// outer-loop error precedence with Pass 2 validation in O(N).
	mut first_dup_idx := examples.len
	for i in 0 .. examples.len {
		uid := examples[i].unit_id
		mut pos := int(fnv1a_64_str(uid) & mask)
		for {
			cur := unit_slots[pos]
			if cur == 0 {
				unit_slots[pos] = i + 1
				break
			}
			if examples[cur - 1].unit_id == uid {
				if cur - 1 < first_dup_idx {
					first_dup_idx = cur - 1
				}
				break
			}
			pos = int(u64(pos + 1) & mask)
		}
	}
	for i in 0 .. examples.len {
		ex := examples[i]
		ex.validate()!
		if ex.split != split {
			return errors.new_literal(err_invalid_input, .invalid_input, 'example split does not match dataset split')
		}
		if i == first_dup_idx {
			return errors.new_literal(err_duplicate_id, .conflict, 'duplicate unit_id in dataset')
		}
	}
	mut hash_total := checked_add_len(4, dataset_id.len)!
	hash_total = checked_add_len(hash_total, 4)!
	hash_total = checked_add_len(hash_total, version.len)!
	hash_total = checked_add_len(hash_total, 4)!
	for i in 0 .. examples.len {
		ex := examples[i]
		hash_total = checked_add_len(hash_total, 4)!
		hash_total = checked_add_len(hash_total, ex.unit_id.len)!
		hash_total = checked_add_len(hash_total, 4)!
		hash_total = checked_add_len(hash_total, ex.input_text.len)!
		hash_total = checked_add_len(hash_total, 4)!
		hash_total = checked_add_len(hash_total, ex.expected_text.len)!
		hash_total = checked_add_len(hash_total, 4)!
		hash_total = checked_add_len(hash_total, ex.rubric_id.len)!
		hash_total = checked_add_len(hash_total, 4)!
		hash_total = checked_add_len(hash_total, ex.source_id.len)!
	}
	mut owned_examples := []Example{len: examples.len, cap: examples.len}
	mut hashes := []inspect.Digest{len: examples.len, cap: examples.len}
	mut hash_buf := []u8{cap: hash_total}
	unsafe { hash_buf.flags.set(.noslices) }
	defer {
		unsafe {
			if hash_buf.cap > 0 {
				hash_buf.free()
			}
		}
	}
	append_len_str(mut hash_buf, dataset_id)
	append_len_str(mut hash_buf, version)
	append_u32_le(mut hash_buf, u32(split))
	for i in 0 .. examples.len {
		ex := examples[i]
		owned_examples[i] = Example{
			unit_id:       clone_str(ex.unit_id)
			input_text:    clone_str(ex.input_text)
			expected_text: clone_str(ex.expected_text)
			rubric_id:     clone_str(ex.rubric_id)
			split:         ex.split
			source_id:     clone_str(ex.source_id)
		}
		hashes[i] = ai.digest_str(ex.input_text)
		append_len_str(mut hash_buf, ex.unit_id)
		append_len_str(mut hash_buf, ex.input_text)
		append_len_str(mut hash_buf, ex.expected_text)
		append_len_str(mut hash_buf, ex.rubric_id)
		append_len_str(mut hash_buf, ex.source_id)
	}
	ds_digest := ai.digest_bytes(hash_buf)
	return Dataset{
		dataset_id:  clone_str(dataset_id)
		version:     clone_str(version)
		split:       split
		initialized: true
		digest_val:  ds_digest
		examples:    owned_examples
		item_hashes: hashes
	}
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
	if !d.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'dataset is uninitialized')
	}
	if index < 0 || index >= d.examples.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'dataset index out of bounds')
	}
	return d.examples[index]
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
	free_str(d.dataset_id)
	free_str(d.version)
	for ex in d.examples {
		free_str(ex.unit_id)
		free_str(ex.input_text)
		free_str(ex.expected_text)
		free_str(ex.rubric_id)
		free_str(ex.source_id)
	}
	unsafe {
		if d.examples.cap > 0 {
			d.examples.free()
		}
		if d.item_hashes.cap > 0 {
			d.item_hashes.free()
		}
	}
	d = Dataset{}
}

// check_no_split_leakage fails closed with err_data_leakage if train_ds and eval_ds share unit_id or content.
pub fn check_no_split_leakage(train_ds &Dataset, eval_ds &Dataset) ! {
	if train_ds == unsafe { nil } || !train_ds.is_valid() || eval_ds == unsafe { nil }
		|| !eval_ds.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'datasets must be initialized')
	}
	if train_ds.split != .train || eval_ds.split == .train {
		return errors.new_literal(err_invalid_input, .invalid_input, 'split leakage check requires train vs non-train dataset')
	}
	check_split_overlap(train_ds, eval_ds, 'train/eval unit_id leakage detected', 'train/eval content leakage detected')!
}

// check_disjoint_splits rejects shared unit IDs or content between any two
// initialized datasets with distinct splits, in either order.
pub fn check_disjoint_splits(left &Dataset, right &Dataset) ! {
	if left == unsafe { nil } || !left.is_valid() || right == unsafe { nil } || !right.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'datasets must be initialized')
	}
	if left.split == right.split {
		return errors.new_literal(err_invalid_input, .invalid_input, 'split leakage check requires distinct dataset splits')
	}
	check_split_overlap(left, right, 'unit_id leakage detected across splits', 'content leakage detected across splits')!
}

fn check_split_overlap(left &Dataset, right &Dataset, unit_msg string, content_msg string) ! {
	slot_cap := index_table_cap(left.examples.len)!
	mask := u64(slot_cap - 1)
	mut unit_slots := []int{len: slot_cap, cap: slot_cap}
	mut hash_slots := []int{len: slot_cap, cap: slot_cap}
	unsafe {
		unit_slots.flags.set(.noslices)
		hash_slots.flags.set(.noslices)
	}
	defer {
		unsafe {
			unit_slots.free()
			hash_slots.free()
		}
	}
	for i in 0 .. left.examples.len {
		uid := left.examples[i].unit_id
		mut upos := int(fnv1a_64_str(uid) & mask)
		for {
			cur := unit_slots[upos]
			if cur == 0 {
				unit_slots[upos] = i + 1
				break
			}
			if left.examples[cur - 1].unit_id == uid {
				break
			}
			upos = int(u64(upos + 1) & mask)
		}
		hval := left.item_hashes[i]
		mut hpos := int(digest_hash_u64(hval) & mask)
		for {
			cur := hash_slots[hpos]
			if cur == 0 {
				hash_slots[hpos] = i + 1
				break
			}
			if digests_equal(left.item_hashes[cur - 1], hval) {
				break
			}
			hpos = int(u64(hpos + 1) & mask)
		}
	}
	mut best_left := left.examples.len
	mut best_right := right.examples.len
	mut best_is_content := false
	for j in 0 .. right.examples.len {
		uid := right.examples[j].unit_id
		mut upos := int(fnv1a_64_str(uid) & mask)
		for {
			cur := unit_slots[upos]
			if cur == 0 {
				break
			}
			if left.examples[cur - 1].unit_id == uid {
				ti := cur - 1
				if ti < best_left || (ti == best_left && (j < best_right
					|| (j == best_right && best_is_content))) {
					best_left = ti
					best_right = j
					best_is_content = false
				}
				break
			}
			upos = int(u64(upos + 1) & mask)
		}
		hval := right.item_hashes[j]
		mut hpos := int(digest_hash_u64(hval) & mask)
		for {
			cur := hash_slots[hpos]
			if cur == 0 {
				break
			}
			if digests_equal(left.item_hashes[cur - 1], hval) {
				ti := cur - 1
				if ti < best_left || (ti == best_left && j < best_right) {
					best_left = ti
					best_right = j
					best_is_content = true
				}
				break
			}
			hpos = int(u64(hpos + 1) & mask)
		}
	}
	if best_left < left.examples.len {
		if best_is_content {
			return errors.new_literal(err_data_leakage, .conflict, content_msg)
		}
		return errors.new_literal(err_data_leakage, .conflict, unit_msg)
	}
}

// validate checks ScorerRef function pointer, identifiers, metric, and judge_kind.
pub fn (s ScorerRef) validate() ! {
	if s.score_fn == unsafe { nil } || !ai.is_safe_id(s.scorer_id) || s.version == ''
		|| s.metric == .unset || s.judge_kind == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid scorer reference')
	}
}

// validate checks RegressionPolicy thresholds, finite confidence_z, alpha in (0, 1), and min_samples.
pub fn (p RegressionPolicy) validate() ! {
	if !math.is_finite(p.min_pass_rate) || !math.is_finite(p.baseline_pass_rate)
		|| !math.is_finite(p.max_regression_delta) || !math.is_finite(p.confidence_z)
		|| !math.is_finite(p.alpha) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'regression policy floats must be finite')
	}
	if p.min_pass_rate < 0.0 || p.min_pass_rate > 1.0 || p.baseline_pass_rate < 0.0
		|| p.baseline_pass_rate > 1.0 || p.max_regression_delta < 0.0 || p.confidence_z <= 0.0
		|| p.min_samples <= 0 || p.alpha <= 0.0 || p.alpha >= 1.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid regression policy bounds')
	}
}

// trace_count returns the number of redacted TraceRecords in EvalReport.
pub fn (r &EvalReport) trace_count() int {
	return r.traces.len
}

// trace_at returns the TraceRecord at index, or err_out_of_bounds.
pub fn (r &EvalReport) trace_at(index int) !TraceRecord {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'eval report is uninitialized')
	}
	if index < 0 || index >= r.traces.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'trace index out of bounds')
	}
	return r.traces[index]
}

// destroy releases EvalReport trace storage idempotently under -gc none.
pub fn (mut r EvalReport) destroy() {
	if !r.initialized {
		return
	}
	r.initialized = false
	free_str(r.dataset_id)
	for tr in r.traces {
		free_str(tr.unit_id)
		free_str(tr.scorer_id)
	}
	unsafe {
		if r.traces.cap > 0 {
			r.traces.free()
		}
	}
	r = EvalReport{}
}

fn mean_from_quot_rem(quot u64, rem u64, n u64) f64 {
	if n == 0 || (quot == 0 && rem == 0) {
		return 0.0
	}
	if quot == 0 {
		return f64(rem) / f64(n)
	}
	mut bit_len := 0
	mut tmp := quot
	for tmp > 0 {
		bit_len++
		tmp >>= 1
	}
	if bit_len < 53 {
		frac_bits := 53 - bit_len
		mut sig := quot
		mut cur_rem := rem
		for _ in 0 .. frac_bits {
			sig <<= 1
			if cur_rem >= n - cur_rem {
				sig |= u64(1)
				cur_rem = cur_rem - (n - cur_rem)
			} else {
				cur_rem = cur_rem + cur_rem
			}
		}
		rem_comp := n - cur_rem
		if cur_rem > rem_comp || (cur_rem == rem_comp && (sig & u64(1)) == 1) {
			sig += 1
		}
		return math.ldexp(f64(sig), -frac_bits)
	}
	shift := bit_len - 53
	if shift == 0 {
		mut sig := quot
		rem_comp := n - rem
		if rem > rem_comp || (rem == rem_comp && (sig & u64(1)) == 1) {
			sig += 1
		}
		return f64(sig)
	}
	mut sig := quot >> u64(shift)
	low_int := quot & ((u64(1) << u64(shift)) - u64(1))
	half_int := u64(1) << u64(shift - 1)
	if low_int > half_int || (low_int == half_int && (rem > 0 || (sig & u64(1)) == 1)) {
		sig += 1
	}
	return math.ldexp(f64(sig), shift)
}

fn wilson_ci(passed int, failed int, z f64) (f64, f64) {
	observable := passed + failed
	if observable <= 0 {
		return 0.0, 1.0
	}
	n := f64(observable)
	sqrt_n := math.sqrt(n)
	if passed == 0 {
		ci_high := if z < sqrt_n {
			s := z / sqrt_n
			q := s * s
			q / (1.0 + q)
		} else {
			u := sqrt_n / z
			t := u * u
			1.0 / (1.0 + t)
		}
		return 0.0, math.min(1.0, ci_high)
	}
	if failed == 0 {
		ci_low := if z < sqrt_n {
			s := z / sqrt_n
			q := s * s
			1.0 / (1.0 + q)
		} else {
			u := sqrt_n / z
			t := u * u
			t / (1.0 + t)
		}
		return math.max(0.0, ci_low), 1.0
	}
	p := f64(passed) / n
	qp := f64(failed) / n
	mut ci_low := 0.0
	mut ci_high := 1.0
	if z < sqrt_n {
		s := z / sqrt_n
		q := s * s
		a_lo := p + 0.5 * q
		a_hi := qp + 0.5 * q
		b := s * math.sqrt(p * qp + 0.25 * q)
		ci_low = (p * p) / (a_lo + b)
		ci_high = 1.0 - (qp * qp) / (a_hi + b)
	} else {
		u := sqrt_n / z
		t := u * u
		a_lo := 0.5 + p * t
		a_hi := 0.5 + qp * t
		b := math.sqrt(0.25 + t * p * qp)
		pu := p * u
		qpu := qp * u
		ci_low = (pu * pu) / (a_lo + b)
		ci_high = 1.0 - (qpu * qpu) / (a_hi + b)
	}
	return math.max(0.0, math.min(p, ci_low)), math.min(1.0, math.max(p, ci_high))
}

// run_suite evaluates model outputs against ds using an independent ScorerRef and RegressionPolicy.
pub fn run_suite(ctx &bctx.Context, ds &Dataset, outputs []string, scorer ScorerRef, policy RegressionPolicy, redaction errors.RedactionPolicy) !EvalReport {
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if ds == unsafe { nil } || !ds.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'dataset is uninitialized')
	}
	scorer.validate()!
	policy.validate()!
	redaction.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid redaction policy')
	}
	if outputs.len != ds.len() {
		return errors.new_literal(err_invalid_input, .invalid_input, 'outputs length must match dataset length')
	}
	n_items := ds.len()
	mut traces := []TraceRecord{len: n_items, cap: n_items}
	mut ok := false
	defer {
		if !ok {
			for tr in traces {
				free_str(tr.unit_id)
				free_str(tr.scorer_id)
			}
			unsafe {
				if traces.cap > 0 {
					traces.free()
				}
			}
		}
	}
	mut passed := 0
	mut failed := 0
	mut unobservable := 0
	n_u64 := u64(n_items)
	mut cost_quot := u64(0)
	mut cost_rem := u64(0)
	for i in 0 .. n_items {
		ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
		ex := ds.examples[i]
		out := scorer.score_fn(scorer.self, ctx, ex, outputs[i])!
		if out.outcome == .unset {
			return errors.new_literal(err_invalid_input, .invalid_input, 'scorer returned unset outcome')
		}
		if !math.is_finite(out.score) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'scorer returned non-finite score')
		}
		match out.outcome {
			.pass_zero { passed++ }
			.fail_one { failed++ }
			.unobservable { unobservable++ }
			.unset {}
		}
		if n_u64 > 0 {
			q := out.token_cost / n_u64
			r := out.token_cost % n_u64
			cost_quot += q
			rem_room := n_u64 - cost_rem
			if r >= rem_room {
				cost_quot += 1
				cost_rem = r - rem_room
			} else {
				cost_rem += r
			}
		}
		traces[i] = TraceRecord{
			unit_id:          clone_str(ex.unit_id)
			outcome:          out.outcome
			score:            out.score
			token_cost:       out.token_cost
			scorer_id:        clone_str(scorer.scorer_id)
			secrets_redacted: true
		}
	}
	observable := passed + failed
	pass_rate := if observable > 0 { f64(passed) / f64(observable) } else { 0.0 }
	ci_low, ci_high := wilson_ci(passed, failed, policy.confidence_z)
	mean_cost := mean_from_quot_rem(cost_quot, cost_rem, n_u64)
	verdict := if observable < policy.min_samples {
		RegressionVerdict.inconclusive_sample_size
	} else if pass_rate < policy.min_pass_rate
		|| (policy.baseline_pass_rate - pass_rate) > policy.max_regression_delta {
		RegressionVerdict.regressed
	} else {
		RegressionVerdict.passed
	}
	ok = true
	return EvalReport{
		dataset_id:   clone_str(ds.dataset_id)
		split:        ds.split
		judge_kind:   scorer.judge_kind
		total:        n_items
		passed:       passed
		failed:       failed
		unobservable: unobservable
		pass_rate:    pass_rate
		ci_low:       ci_low
		ci_high:      ci_high
		mean_cost:    mean_cost
		verdict:      verdict
		initialized:  true
		traces:       traces
	}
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
	match s.kind {
		.unset {
			return errors.new_literal(err_invalid_input, .invalid_input, 'riskweir seed must not be unset')
		}
		.int_seed {}
		.str_seed {
			if s.str_val == '' {
				return errors.new_literal(err_invalid_input, .invalid_input, 'riskweir string seed must not be empty')
			}
		}
	}
}

// build_generation_config_json encodes a canonical JSON object pinning quantization, temperature, and max_tokens.
pub fn build_generation_config_json(quant ai.QuantizationKind, temperature f64, max_tokens int, limits json.JsonLimits) ![]u8 {
	if quant == .unset || !math.is_finite(temperature) || temperature < 0.0 || max_tokens <= 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid generation config parameters')
	}
	limits.validate()!
	mut enc := json.new_encoder(256, limits, .minimal)!
	defer {
		enc.destroy()
	}
	enc.begin_object()!
	enc.write_key('max_tokens')!
	enc.write_i64(i64(max_tokens))!
	enc.write_key('quantization')!
	enc.write_string(ai.quantization_name(quant))!
	enc.write_key('temperature')!
	enc.write_f64(temperature)!
	enc.end_object()!
	enc.finish()!
	view := enc.bytes_view()
	mut out := []u8{len: view.len, cap: view.len}
	for i in 0 .. view.len {
		out[i] = view[i]
	}
	return out
}

// validate checks all 12 RiskweirLineage fields, immutable sha256:/git: digests, and valid JSON object generation_config_json.
pub fn (l RiskweirLineage) validate() ! {
	if l.model_id == '' || l.model_digest == '' || l.prompt_id == '' || l.prompt_digest == ''
		|| l.dataset_id == '' || l.dataset_digest == '' || l.split == '' || l.runner_id == ''
		|| l.runner_version == '' || l.scorer_id == '' || l.scorer_digest == ''
		|| l.generation_config_json.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'riskweir lineage fields must all be non-empty')
	}
	if !is_valid_pinned_digest(l.model_digest) || !is_valid_pinned_digest(l.prompt_digest)
		|| !is_valid_pinned_digest(l.dataset_digest) || !is_valid_pinned_digest(l.scorer_digest) {
		return errors.new_literal(err_invalid_digest, .invalid_input, 'riskweir digest must be sha256:<64 hex> or git:<40 hex>')
	}
	lim := json.JsonLimits{
		max_bytes:        u64(l.generation_config_json.len) + 64
		max_depth:        32
		max_tokens:       4096
		max_string_bytes: 65536
		max_members:      512
	}
	mut doc := json.parse(l.generation_config_json, lim, .reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'generation_config_json must be valid JSON')
	}
	defer {
		doc.destroy()
	}
	root := doc.root() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_input, .invalid_input, 'generation_config_json root missing')
	}
	if root.kind() != .object_val {
		return errors.new_literal(err_invalid_input, .invalid_input, 'generation_config_json must be a JSON object')
	}
}

// validate checks RiskweirAttestation status, sampling_plan_id, and attested_by rules.
pub fn (a RiskweirAttestation) validate() ! {
	if a.status == .unset || a.sampling_plan_id == '' {
		return errors.new_literal(err_invalid_input, .invalid_input, 'riskweir attestation status and sampling_plan_id required')
	}
	if a.status == .attested_iid && a.attested_by == '' {
		return errors.new_literal(err_invalid_input, .invalid_input, 'attested_iid requires non-empty attested_by')
	}
}

// validate checks RiskweirTrial identifiers, outcome/unobservable_reason pairing, and UTC RFC3339 Z timestamp.
pub fn (t RiskweirTrial) validate() ! {
	if t.attempt_id == '' || t.unit_id == '' || t.outcome == .unset {
		return errors.new_literal(err_invalid_input, .invalid_input, 'riskweir trial requires attempt_id, unit_id, and outcome')
	}
	t.seed.validate()!
	is_unobs := t.outcome == .unobservable
	has_reason := t.unobservable_reason != ''
	if is_unobs != has_reason {
		return errors.new_literal(err_invalid_input, .invalid_input, 'unobservable_reason must be set iff outcome is unobservable')
	}
	if t.recorded_at_utc == '' || !t.recorded_at_utc.ends_with('Z') {
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'recorded_at_utc must be UTC RFC3339 ending with Z')
	}
	_ = clock.parse(t.recorded_at_utc) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'invalid UTC RFC3339 timestamp')
	}
}

// validate checks RiskweirPolicyMeta preregistered bounds: 0 < alternative_q < null_threshold < 1 and 0 < alpha < 1.
pub fn (p RiskweirPolicyMeta) validate() ! {
	if p.family_id == '' || p.rule_id != 'bernoulli_lr_v1' {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid riskweir policy family_id or rule_id')
	}
	if !math.is_finite(p.alternative_q) || !math.is_finite(p.null_threshold)
		|| !math.is_finite(p.alpha) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'riskweir policy parameters must be finite')
	}
	if !(0.0 < p.alternative_q && p.alternative_q < p.null_threshold && p.null_threshold < 1.0) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'riskweir policy requires 0 < alternative_q < null_threshold < 1')
	}
	if !(0.0 < p.alpha && p.alpha < 1.0) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'riskweir policy requires 0 < alpha < 1')
	}
	if p.has_max_trials && p.max_trials <= 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'riskweir policy max_trials must be > 0')
	}
}

fn attestation_status_name(s RiskweirAttestationStatus) string {
	return match s {
		.attested_iid { 'attested_iid' }
		.unattested { 'unattested' }
		.correlated { 'correlated' }
		.mixed { 'mixed' }
		.unset { 'unset' }
	}
}

fn encode_riskweir_row_into(t RiskweirTrial, attest RiskweirAttestation, lin_view []u8, gen_buf []u8, gen_len int, limits json.JsonLimits, mut out []u8) ! {
	row_str_bytes := t.attempt_id.len + t.cluster_id.len + t.recorded_at_utc.len + t.seed.str_val.len +
		t.unit_id.len + t.unobservable_reason.len + attest.attested_by.len +
		attest.sampling_plan_id.len
	row_cap := row_str_bytes * 6 + 512
	mut row_enc := json.new_encoder(row_cap, limits, .minimal)!
	defer {
		row_enc.destroy()
	}
	row_enc.begin_object()!
	row_enc.write_key('attempt_id')!
	row_enc.write_string(t.attempt_id)!
	row_enc.write_key('cluster_id')!
	if t.cluster_id == '' {
		row_enc.write_null()!
	} else {
		row_enc.write_string(t.cluster_id)!
	}
	row_enc.write_key('outcome')!
	match t.outcome {
		.pass_zero { row_enc.write_i64(0)! }
		.fail_one { row_enc.write_i64(1)! }
		.unobservable { row_enc.write_null()! }
		.unset {}
	}
	row_enc.write_key('protocol_attestation')!
	row_enc.begin_object()!
	row_enc.write_key('attested_by')!
	if attest.attested_by == '' {
		row_enc.write_null()!
	} else {
		row_enc.write_string(attest.attested_by)!
	}
	row_enc.write_key('sampling_plan_id')!
	row_enc.write_string(attest.sampling_plan_id)!
	row_enc.write_key('status')!
	row_enc.write_string(attestation_status_name(attest.status))!
	row_enc.end_object()!
	row_enc.write_key('recorded_at')!
	row_enc.write_string(t.recorded_at_utc)!
	row_enc.write_key('seed')!
	if t.seed.kind == .int_seed {
		row_enc.write_i64(t.seed.int_val)!
	} else {
		row_enc.write_string(t.seed.str_val)!
	}
	row_enc.write_key('source_adapter')!
	row_enc.write_string('neutral')!
	row_enc.write_key('unit_id')!
	row_enc.write_string(t.unit_id)!
	row_enc.write_key('unobservable_reason')!
	if t.unobservable_reason == '' {
		row_enc.write_null()!
	} else {
		row_enc.write_string(t.unobservable_reason)!
	}
	row_enc.write_key('lineage')!
	row_enc.write_i64(0)!
	row_enc.end_object()!
	row_enc.finish()!
	rv := row_enc.bytes_view()
	// rv ends with ',"lineage":0}' (replace trailing '0}' with spliced lineage object + '}').
	mut next_len := checked_add_len(out.len, rv.len - 2)!
	next_len = checked_add_len(next_len, lin_view.len - 2)!
	next_len = checked_add_len(next_len, gen_len)!
	_ = checked_add_len(next_len, 3)!
	for i in 0 .. rv.len - 2 {
		out << rv[i]
	}
	for i in 0 .. lin_view.len - 2 {
		out << lin_view[i]
	}
	for i in 0 .. gen_len {
		out << gen_buf[i]
	}
	out << `}`
	out << `}`
	out << `\n`
}

fn encode_riskweir_jsonl_bytes(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, limits json.JsonLimits) ![]u8 {
	lineage.validate()!
	attest.validate()!
	limits.validate()!
	if trials.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'trials must not be empty')
	}
	slot_cap := index_table_cap(trials.len)!
	mask := u64(slot_cap - 1)
	mut unit_slots := []int{len: slot_cap, cap: slot_cap}
	mut attempt_slots := []int{len: slot_cap, cap: slot_cap}
	unsafe {
		unit_slots.flags.set(.noslices)
		attempt_slots.flags.set(.noslices)
	}
	defer {
		unsafe {
			unit_slots.free()
			attempt_slots.free()
		}
	}
	// Pass 1: index first occurrences of unit_id and attempt_id to preserve exact
	// outer-loop validation-vs-duplicate error precedence in O(N).
	mut first_dup_idx := trials.len
	for i in 0 .. trials.len {
		t := trials[i]
		mut upos := int(fnv1a_64_str(t.unit_id) & mask)
		for {
			cur := unit_slots[upos]
			if cur == 0 {
				unit_slots[upos] = i + 1
				break
			}
			if trials[cur - 1].unit_id == t.unit_id {
				if cur - 1 < first_dup_idx {
					first_dup_idx = cur - 1
				}
				break
			}
			upos = int(u64(upos + 1) & mask)
		}
		mut apos := int(fnv1a_64_str(t.attempt_id) & mask)
		for {
			cur := attempt_slots[apos]
			if cur == 0 {
				attempt_slots[apos] = i + 1
				break
			}
			if trials[cur - 1].attempt_id == t.attempt_id {
				if cur - 1 < first_dup_idx {
					first_dup_idx = cur - 1
				}
				break
			}
			apos = int(u64(apos + 1) & mask)
		}
	}
	for i in 0 .. trials.len {
		trials[i].validate()!
		if i == first_dup_idx {
			return errors.new_literal(err_duplicate_id, .conflict, 'duplicate unit_id or attempt_id in trials')
		}
	}
	// Canonicalize generation_config_json into a compact JSON object.
	mut gen_doc := json.parse(lineage.generation_config_json, limits, .reject)!
	defer {
		gen_doc.destroy()
	}
	gen_root := gen_doc.root()!
	if gen_root.kind() != .object_val {
		return errors.new_literal(err_invalid_input, .invalid_input, 'generation_config_json must be a JSON object')
	}
	mut gen_buf := []u8{len: lineage.generation_config_json.len * 6 + 64, cap: lineage.generation_config_json.len * 6 + 64}
	defer {
		unsafe {
			gen_buf.free()
		}
	}
	gen_len := json.encode_canonical_from_view_into(mut gen_buf, gen_root, limits, .minimal)!

	// Pre-encode lineage object with generation_config as the final key placeholder "0}" so we can splice gen_buf[..gen_len] cleanly.
	lin_str_bytes := lineage.dataset_digest.len + lineage.dataset_id.len + lineage.model_digest.len +
		lineage.model_id.len + lineage.prompt_digest.len + lineage.prompt_id.len +
		lineage.runner_id.len + lineage.runner_version.len + lineage.scorer_digest.len +
		lineage.scorer_id.len + lineage.split.len
	lin_cap := lin_str_bytes * 6 + 512
	mut lin_enc := json.new_encoder(lin_cap, limits, .minimal)!
	defer {
		lin_enc.destroy()
	}
	lin_enc.begin_object()!
	lin_enc.write_key('dataset_digest')!
	lin_enc.write_string(lineage.dataset_digest)!
	lin_enc.write_key('dataset_id')!
	lin_enc.write_string(lineage.dataset_id)!
	lin_enc.write_key('model_digest')!
	lin_enc.write_string(lineage.model_digest)!
	lin_enc.write_key('model_id')!
	lin_enc.write_string(lineage.model_id)!
	lin_enc.write_key('prompt_digest')!
	lin_enc.write_string(lineage.prompt_digest)!
	lin_enc.write_key('prompt_id')!
	lin_enc.write_string(lineage.prompt_id)!
	lin_enc.write_key('runner_id')!
	lin_enc.write_string(lineage.runner_id)!
	lin_enc.write_key('runner_version')!
	lin_enc.write_string(lineage.runner_version)!
	lin_enc.write_key('scorer_digest')!
	lin_enc.write_string(lineage.scorer_digest)!
	lin_enc.write_key('scorer_id')!
	lin_enc.write_string(lineage.scorer_id)!
	lin_enc.write_key('split')!
	lin_enc.write_string(lineage.split)!
	lin_enc.write_key('generation_config')!
	lin_enc.write_i64(0)!
	lin_enc.end_object()!
	lin_enc.finish()!
	lin_view := lin_enc.bytes_view()
	row_est := u64(lin_view.len) + u64(gen_len) + u64(1024)
	mut out_cap := 4096
	if u64(trials.len) <= u64(1 << 28) / row_est {
		est := u64(trials.len) * row_est
		out_cap = if est > u64(4096) { int(est) } else { 4096 }
	} else {
		out_cap = 1 << 26
	}
	mut out := []u8{cap: out_cap}
	out.flags.set(.noslices)
	mut ok := false
	defer {
		if !ok && out.cap > 0 {
			unsafe { out.free() }
		}
	}
	for t in trials {
		encode_riskweir_row_into(t, attest, lin_view, gen_buf, gen_len, limits, mut out)!
	}
	ok = true
	return out
}

// export_riskweir_neutral_jsonl_into writes Riskweir-compatible neutral JSONL rows into dst atomically.
pub fn export_riskweir_neutral_jsonl_into(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, mut dst []u8, limits json.JsonLimits) !int {
	encoded := encode_riskweir_jsonl_bytes(trials, lineage, attest, limits)!
	defer {
		unsafe {
			if encoded.cap > 0 {
				encoded.free()
			}
		}
	}
	if encoded.len > dst.len {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination buffer too small for riskweir jsonl')
	}
	for i in 0 .. encoded.len {
		dst[i] = encoded[i]
	}
	return encoded.len
}

// export_riskweir_neutral_jsonl encodes trials into an owned Riskweir-compatible neutral JSONL byte buffer.
pub fn export_riskweir_neutral_jsonl(trials []RiskweirTrial, lineage RiskweirLineage, attest RiskweirAttestation, limits json.JsonLimits) ![]u8 {
	return encode_riskweir_jsonl_bytes(trials, lineage, attest, limits)
}
