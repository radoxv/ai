// Module generate implements pull-based streaming token generation with
// backpressure, cancellation, explicit stop reasons, budget accounting, and
// conditioned deterministic sampling via kernels.random.
module generate

import ai
import ai.tokenizer
import base.context as bctx
import base.errors
import base.resources
import kernels.random
import math

// Local stable error codes for module ai.generate (150800..150899).
pub const err_invalid_config = 150801
pub const err_uninitialized = 150802
pub const err_closed = 150803
pub const err_invalid_input = 150804
pub const err_nan_or_inf = 150805
pub const err_all_masked = 150806
pub const err_budget_exceeded = 150807
pub const err_limit_exceeded = 150808
pub const err_provider_failed = 150809
pub const err_invalid_context = 150810
pub const err_canceled = 150811
pub const err_deadline_exceeded = 150812
pub const err_not_implemented = 150899

// StopReason distinguishes normal end-of-sequence, token/stop limits, and cancellation/errors.
// Zero value .unset fails closed.
pub enum StopReason {
	unset
	running
	eos_token
	max_tokens
	stop_sequence
	canceled
	deadline_exceeded
	budget_exhausted
	provider_error
}

// SamplingStrategy selects how next-token logits are transformed into a TokenId.
// Zero value .unset fails closed.
pub enum SamplingStrategy {
	unset
	greedy
	temperature_top_k
	temperature_top_p
	temperature_top_k_top_p
}

// SamplerConfig configures sampling strategy, temperature, top-k/top-p cutoffs, and PRNG seed.
pub struct SamplerConfig {
pub:
	strategy           SamplingStrategy
	temperature        f64
	top_k              int
	top_p              f64
	seed               u64
	rng_algo           random.Algorithm
	repetition_penalty f64
}

struct SamplerScratch {
mut:
	buf_idxs  &int = unsafe { nil }
	buf_probs &f64 = unsafe { nil }
	buf_zs    &f64 = unsafe { nil }
	tmp_idxs  &int = unsafe { nil }
	tmp_probs &f64 = unsafe { nil }
	buf_cap   int
	zs_cap    int
	merge_cap int
}

// Sampler selects next tokens from logit vectors using conditioned deterministic PRNG state.
pub struct Sampler {
mut:
	initialized    bool
	cfg            SamplerConfig
	rng            random.Rng
	scratch_handle uint
}

// GenerationOptions configures token/time ceilings, stop criteria, and sampler parameters.
pub struct GenerationOptions {
pub:
	max_new_tokens    u32
	max_prompt_tokens u32
	max_time_ms       u64
	eos_token_id      tokenizer.TokenId
	has_eos_token     bool
	stop_token_ids    []tokenizer.TokenId
	stop_sequences    []string
	sampler           SamplerConfig
	stream_buffer_cap int
}

// TokenChunk represents one emitted token step from TokenStream.next.
pub struct TokenChunk {
pub:
	token_id tokenizer.TokenId
	text     string
	index    u32
	logprob  f64
	is_final bool
mut:
	owned bool
}

// NextLogitsFn fills dst with next-step logits given cooperative ctx and sequence generated so far.
pub type NextLogitsFn = fn (self voidptr, ctx &bctx.Context, step u32, history []tokenizer.TokenId, mut dst []f64) !int

// TokenGeneratorRef is a provider vtable yielding next-step logit vectors.
pub struct TokenGeneratorRef {
pub:
	self           voidptr      = unsafe { nil }
	next_logits_fn NextLogitsFn = unsafe { nil }
	vocab_size     int
	provider_id    string
}

// LogitTableGenerator is a deterministic pure-V reference generator returning scripted logit rows.
pub struct LogitTableGenerator {
mut:
	initialized bool
	rows        [][]f64
	vocab_size  int
	provider_id string
}

// TokenStream is a pull-based streaming generation cursor with cancellation and stop-reason tracking.
pub struct TokenStream {
mut:
	initialized   bool
	closed        bool
	finished      bool
	reason        StopReason
	opts          GenerationOptions
	sampler       Sampler
	generator     TokenGeneratorRef
	tok           &tokenizer.Tokenizer = unsafe { nil }
	history       []tokenizer.TokenId
	logits_buf    []f64
	emitted_text  []u8
	held_leases   []resources.Lease
	prompt_tokens u64
	gen_tokens    u64
	step          u32
	start_mono_ns u64
	has_started   bool
}

fn clone_str_owned(s string) string {
	return if s == '' { '' } else { s.clone() }
}

fn free_str_owned(s string) {
	if s != '' {
		unsafe { s.free() }
	}
}

fn bytes_contains_str(hay []u8, needle string) bool {
	if needle == '' || needle.len > hay.len {
		return false
	}
	limit := hay.len - needle.len
	for i := 0; i <= limit; i++ {
		mut matched := true
		for j := 0; j < needle.len; j++ {
			if hay[i + j] != needle[j] {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

const merge_insertion_cutoff = 20
const introselect_insertion_cutoff = 32
const topk_introselect_min_k = 512

@[inline]
fn candidate_is_worse(p_a f64, id_a int, p_b f64, id_b int) bool {
	return p_a < p_b || (p_a == p_b && id_a > id_b)
}

@[inline]
fn candidate_is_better_or_eq(p_a f64, id_a int, p_b f64, id_b int) bool {
	return p_a > p_b || (p_a == p_b && id_a <= id_b)
}

@[inline]
fn candidate_is_better(p_a f64, id_a int, p_b f64, id_b int) bool {
	return p_a > p_b || (p_a == p_b && id_a < id_b)
}

fn floor_log2(n int) int {
	mut l := 0
	mut v := n
	for v > 1 {
		v >>= 1
		l++
	}
	return l
}

fn c_calloc_checked(count int, elem_size int) !voidptr {
	if count <= 0 || elem_size <= 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'invalid scratch allocation size')
	}
	if u64(count) > max_u64 / u64(elem_size) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'scratch allocation overflow')
	}
	ptr := unsafe { C.calloc(uint(count), uint(elem_size)) }
	if ptr == unsafe { nil } {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'scratch allocation failed')
	}
	return ptr
}

fn (mut sc SamplerScratch) free_buffers() {
	unsafe {
		if sc.buf_idxs != nil {
			C.free(sc.buf_idxs)
			sc.buf_idxs = nil
		}
		if sc.buf_probs != nil {
			C.free(sc.buf_probs)
			sc.buf_probs = nil
		}
		if sc.buf_zs != nil {
			C.free(sc.buf_zs)
			sc.buf_zs = nil
		}
		if sc.tmp_idxs != nil {
			C.free(sc.tmp_idxs)
			sc.tmp_idxs = nil
		}
		if sc.tmp_probs != nil {
			C.free(sc.tmp_probs)
			sc.tmp_probs = nil
		}
	}
	sc.buf_cap = 0
	sc.zs_cap = 0
	sc.merge_cap = 0
}

fn (mut sc SamplerScratch) ensure_primary(needed int) ! {
	if sc.buf_cap >= needed {
		return
	}
	new_idxs := c_calloc_checked(needed, int(sizeof(int)))!
	new_probs := c_calloc_checked(needed, int(sizeof(f64))) or {
		unsafe { C.free(new_idxs) }
		return err
	}
	unsafe {
		if sc.buf_idxs != nil {
			C.free(sc.buf_idxs)
		}
		if sc.buf_probs != nil {
			C.free(sc.buf_probs)
		}
		sc.buf_idxs = &int(new_idxs)
		sc.buf_probs = &f64(new_probs)
	}
	sc.buf_cap = needed
}

fn (mut sc SamplerScratch) ensure_topk(needed int) ! {
	sc.ensure_primary(needed)!
	if sc.zs_cap >= needed {
		return
	}
	new_zs := c_calloc_checked(needed, int(sizeof(f64)))!
	unsafe {
		if sc.buf_zs != nil {
			C.free(sc.buf_zs)
		}
		sc.buf_zs = &f64(new_zs)
	}
	sc.zs_cap = needed
}

fn (mut sc SamplerScratch) ensure_merge(needed int) ! {
	sc.ensure_primary(needed)!
	if sc.merge_cap >= needed {
		return
	}
	new_tidxs := c_calloc_checked(needed, int(sizeof(int)))!
	new_tprobs := c_calloc_checked(needed, int(sizeof(f64))) or {
		unsafe { C.free(new_tidxs) }
		return err
	}
	unsafe {
		if sc.tmp_idxs != nil {
			C.free(sc.tmp_idxs)
		}
		if sc.tmp_probs != nil {
			C.free(sc.tmp_probs)
		}
		sc.tmp_idxs = &int(new_tidxs)
		sc.tmp_probs = &f64(new_tprobs)
	}
	sc.merge_cap = needed
}

fn (mut sc SamplerScratch) heap_sift_up(start int) {
	mut cur := start
	for cur > 0 {
		parent := (cur - 1) / 2
		unsafe {
			if candidate_is_worse(sc.buf_probs[cur], sc.buf_idxs[cur], sc.buf_probs[parent],
				sc.buf_idxs[parent]) {
				ti := sc.buf_idxs[cur]
				tp := sc.buf_probs[cur]
				tz := sc.buf_zs[cur]
				sc.buf_idxs[cur] = sc.buf_idxs[parent]
				sc.buf_probs[cur] = sc.buf_probs[parent]
				sc.buf_zs[cur] = sc.buf_zs[parent]
				sc.buf_idxs[parent] = ti
				sc.buf_probs[parent] = tp
				sc.buf_zs[parent] = tz
				cur = parent
			} else {
				break
			}
		}
	}
}

fn (mut sc SamplerScratch) heap_sift_down(start int, size int) {
	mut cur := start
	for {
		left := cur * 2 + 1
		if left >= size {
			break
		}
		mut worst := left
		right := left + 1
		unsafe {
			if right < size
				&& candidate_is_worse(sc.buf_probs[right], sc.buf_idxs[right], sc.buf_probs[left], sc.buf_idxs[left]) {
				worst = right
			}
			if candidate_is_worse(sc.buf_probs[worst], sc.buf_idxs[worst], sc.buf_probs[cur],
				sc.buf_idxs[cur]) {
				ti := sc.buf_idxs[cur]
				tp := sc.buf_probs[cur]
				tz := sc.buf_zs[cur]
				sc.buf_idxs[cur] = sc.buf_idxs[worst]
				sc.buf_probs[cur] = sc.buf_probs[worst]
				sc.buf_zs[cur] = sc.buf_zs[worst]
				sc.buf_idxs[worst] = ti
				sc.buf_probs[worst] = tp
				sc.buf_zs[worst] = tz
				cur = worst
			} else {
				break
			}
		}
	}
}

fn (mut sc SamplerScratch) insertion_sort_range_desc(lo int, hi int) {
	unsafe {
		for i := lo + 1; i < hi; i++ {
			key_p := sc.buf_probs[i]
			key_id := sc.buf_idxs[i]
			mut j := i - 1
			for j >= lo
				&& (sc.buf_probs[j] < key_p || (sc.buf_probs[j] == key_p && sc.buf_idxs[j] > key_id)) {
				sc.buf_probs[j + 1] = sc.buf_probs[j]
				sc.buf_idxs[j + 1] = sc.buf_idxs[j]
				j--
			}
			sc.buf_probs[j + 1] = key_p
			sc.buf_idxs[j + 1] = key_id
		}
	}
}

fn (mut sc SamplerScratch) merge_runs_primary_to_tmp(left int, mid int, right int) {
	unsafe {
		if mid >= right
			|| candidate_is_better_or_eq(sc.buf_probs[mid - 1], sc.buf_idxs[mid - 1], sc.buf_probs[mid], sc.buf_idxs[mid]) {
			for k := left; k < right; k++ {
				sc.tmp_idxs[k] = sc.buf_idxs[k]
				sc.tmp_probs[k] = sc.buf_probs[k]
			}
			return
		}
		mut a := left
		mut b := mid
		mut out := left
		for a < mid && b < right {
			if candidate_is_better_or_eq(sc.buf_probs[a], sc.buf_idxs[a], sc.buf_probs[b],
				sc.buf_idxs[b]) {
				sc.tmp_idxs[out] = sc.buf_idxs[a]
				sc.tmp_probs[out] = sc.buf_probs[a]
				a++
			} else {
				sc.tmp_idxs[out] = sc.buf_idxs[b]
				sc.tmp_probs[out] = sc.buf_probs[b]
				b++
			}
			out++
		}
		for a < mid {
			sc.tmp_idxs[out] = sc.buf_idxs[a]
			sc.tmp_probs[out] = sc.buf_probs[a]
			a++
			out++
		}
		for b < right {
			sc.tmp_idxs[out] = sc.buf_idxs[b]
			sc.tmp_probs[out] = sc.buf_probs[b]
			b++
			out++
		}
	}
}

fn (mut sc SamplerScratch) merge_runs_tmp_to_primary(left int, mid int, right int) {
	unsafe {
		if mid >= right
			|| candidate_is_better_or_eq(sc.tmp_probs[mid - 1], sc.tmp_idxs[mid - 1], sc.tmp_probs[mid], sc.tmp_idxs[mid]) {
			for k := left; k < right; k++ {
				sc.buf_idxs[k] = sc.tmp_idxs[k]
				sc.buf_probs[k] = sc.tmp_probs[k]
			}
			return
		}
		mut a := left
		mut b := mid
		mut out := left
		for a < mid && b < right {
			if candidate_is_better_or_eq(sc.tmp_probs[a], sc.tmp_idxs[a], sc.tmp_probs[b],
				sc.tmp_idxs[b]) {
				sc.buf_idxs[out] = sc.tmp_idxs[a]
				sc.buf_probs[out] = sc.tmp_probs[a]
				a++
			} else {
				sc.buf_idxs[out] = sc.tmp_idxs[b]
				sc.buf_probs[out] = sc.tmp_probs[b]
				b++
			}
			out++
		}
		for a < mid {
			sc.buf_idxs[out] = sc.tmp_idxs[a]
			sc.buf_probs[out] = sc.tmp_probs[a]
			a++
			out++
		}
		for b < right {
			sc.buf_idxs[out] = sc.tmp_idxs[b]
			sc.buf_probs[out] = sc.tmp_probs[b]
			b++
			out++
		}
	}
}

// sort_candidates_desc sorts [0..n) by (prob desc, id asc) using bottom-up merge sort
// with insertion-sort cutoff and reusable SamplerScratch buffers (O(n log n) worst case).
fn (mut sc SamplerScratch) sort_candidates_desc(n int) {
	if n <= 1 {
		return
	}
	mut lo := 0
	for lo < n {
		rem := n - lo
		hi := if rem > merge_insertion_cutoff { lo + merge_insertion_cutoff } else { n }
		sc.insertion_sort_range_desc(lo, hi)
		lo = hi
	}
	if n <= merge_insertion_cutoff {
		return
	}
	mut width := merge_insertion_cutoff
	mut src_primary := true
	for width < n {
		mut left := 0
		for left < n {
			rem := n - left
			mid := if rem > width { left + width } else { n }
			right := if rem > width && rem - width > width { mid + width } else { n }
			if src_primary {
				sc.merge_runs_primary_to_tmp(left, mid, right)
			} else {
				sc.merge_runs_tmp_to_primary(left, mid, right)
			}
			left = right
		}
		src_primary = !src_primary
		if width > max_int / 2 {
			break
		}
		width *= 2
	}
	if !src_primary {
		unsafe {
			for i := 0; i < n; i++ {
				sc.buf_idxs[i] = sc.tmp_idxs[i]
				sc.buf_probs[i] = sc.tmp_probs[i]
			}
		}
	}
}

@[inline]
fn (mut sc SamplerScratch) swap_primary(a int, b int) {
	unsafe {
		ti := sc.buf_idxs[a]
		tp := sc.buf_probs[a]
		sc.buf_idxs[a] = sc.buf_idxs[b]
		sc.buf_probs[a] = sc.buf_probs[b]
		sc.buf_idxs[b] = ti
		sc.buf_probs[b] = tp
	}
}

fn (mut sc SamplerScratch) heap_sift_down_range(base int, start int, size int) {
	mut cur := start
	for {
		left := cur * 2 + 1
		if left >= size {
			break
		}
		mut worst := left
		right := left + 1
		unsafe {
			if right < size
				&& candidate_is_worse(sc.buf_probs[base + right], sc.buf_idxs[base + right], sc.buf_probs[base + left], sc.buf_idxs[base + left]) {
				worst = right
			}
			if candidate_is_worse(sc.buf_probs[base + worst], sc.buf_idxs[base + worst],
				sc.buf_probs[base + cur], sc.buf_idxs[base + cur]) {
				sc.swap_primary(base + cur, base + worst)
				cur = worst
			} else {
				break
			}
		}
	}
}

fn (mut sc SamplerScratch) heapsort_range_desc(lo int, hi int) {
	n := hi - lo
	if n <= 1 {
		return
	}
	for i := n / 2 - 1; i >= 0; i-- {
		sc.heap_sift_down_range(lo, i, n)
	}
	for end := n - 1; end > 0; end-- {
		sc.swap_primary(lo, lo + end)
		sc.heap_sift_down_range(lo, 0, end)
	}
}

fn (mut sc SamplerScratch) median3_to_mid(lo int, mid int, hi_last int) {
	unsafe {
		if candidate_is_better(sc.buf_probs[mid], sc.buf_idxs[mid], sc.buf_probs[lo], sc.buf_idxs[lo]) {
			sc.swap_primary(lo, mid)
		}
		if candidate_is_better(sc.buf_probs[hi_last], sc.buf_idxs[hi_last], sc.buf_probs[lo],
			sc.buf_idxs[lo]) {
			sc.swap_primary(lo, hi_last)
		}
		if candidate_is_better(sc.buf_probs[hi_last], sc.buf_idxs[hi_last], sc.buf_probs[mid],
			sc.buf_idxs[mid]) {
			sc.swap_primary(mid, hi_last)
		}
	}
}

// partition_hoare_desc partitions [lo..hi) (hi - lo >= 3) under strict total order
// (prob desc, id asc) returning cut in [lo + 1, hi - 1] with [lo..cut) >= piv >= [cut..hi).
fn (mut sc SamplerScratch) partition_hoare_desc(lo int, hi int) int {
	mid := lo + (hi - lo) / 2
	hi_last := hi - 1
	sc.median3_to_mid(lo, mid, hi_last)
	piv_p := unsafe { sc.buf_probs[mid] }
	piv_id := unsafe { sc.buf_idxs[mid] }
	mut i := lo
	mut j := hi_last
	unsafe {
		for {
			for {
				i++
				if !candidate_is_better(sc.buf_probs[i], sc.buf_idxs[i], piv_p, piv_id) {
					break
				}
			}
			for {
				j--
				if !candidate_is_worse(sc.buf_probs[j], sc.buf_idxs[j], piv_p, piv_id) {
					break
				}
			}
			if i >= j {
				return i
			}
			sc.swap_primary(i, j)
		}
	}
	return i
}

// introselect_topk_with_limit partitions [0..n) in-place so [0..k) holds the exact k
// best elements under (prob desc, id asc), falling back to heapsort when depth hits 0.
fn (mut sc SamplerScratch) introselect_topk_with_limit(n int, k int, depth_limit_in int) {
	if k <= 0 || k >= n {
		return
	}
	mut lo := 0
	mut hi := n
	mut depth_limit := depth_limit_in
	for hi - lo > introselect_insertion_cutoff {
		if depth_limit <= 0 {
			sc.heapsort_range_desc(lo, hi)
			return
		}
		depth_limit--
		cut := sc.partition_hoare_desc(lo, hi)
		if k <= cut {
			hi = cut
		} else {
			lo = cut
		}
	}
	sc.insertion_sort_range_desc(lo, hi)
}

// introselect_topk partitions [0..n) in-place so [0..k) holds the exact k best
// elements under (prob desc, id asc), falling back to heapsort when depth hits 0.
fn (mut sc SamplerScratch) introselect_topk(n int, k int) {
	sc.introselect_topk_with_limit(n, k, 2 * floor_log2(n) + 2)
}

// introsort_range_desc_with_limit sorts [lo_in..hi_in) in-place in descending
// (prob desc, id asc) order with O(log n) explicit stack and heapsort fallback.
fn (mut sc SamplerScratch) introsort_range_desc_with_limit(lo_in int, hi_in int, depth_limit_in int) {
	if hi_in - lo_in <= 1 {
		return
	}
	mut stack_lo := [64]int{}
	mut stack_hi := [64]int{}
	mut stack_depth := [64]int{}
	stack_lo[0] = lo_in
	stack_hi[0] = hi_in
	stack_depth[0] = depth_limit_in
	mut sp := 1
	for sp > 0 {
		sp--
		mut lo := stack_lo[sp]
		mut hi := stack_hi[sp]
		mut depth := stack_depth[sp]
		for hi - lo > merge_insertion_cutoff {
			if depth <= 0 || sp >= 63 {
				sc.heapsort_range_desc(lo, hi)
				lo = hi
				break
			}
			depth--
			cut := sc.partition_hoare_desc(lo, hi)
			left_len := cut - lo
			right_len := hi - cut
			if left_len > right_len {
				stack_lo[sp] = lo
				stack_hi[sp] = cut
				stack_depth[sp] = depth
				sp++
				lo = cut
			} else {
				stack_lo[sp] = cut
				stack_hi[sp] = hi
				stack_depth[sp] = depth
				sp++
				hi = cut
			}
		}
		if hi - lo > 1 {
			sc.insertion_sort_range_desc(lo, hi)
		}
	}
}

// introsort_range_desc sorts [lo_in..hi_in) in-place in descending (prob desc, id asc)
// order with O(log n) explicit stack and worst-case heapsort fallback.
fn (mut sc SamplerScratch) introsort_range_desc(lo_in int, hi_in int) {
	sc.introsort_range_desc_with_limit(lo_in, hi_in, 2 * floor_log2(hi_in - lo_in) + 2)
}

fn (mut s Sampler) sample_impl(logits []f64, allowed []bool, has_mask bool) !tokenizer.TokenId {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sampler is not initialized')
	}
	if logits.len == 0 {
		return errors.new_literal(err_invalid_input, .invalid_input, 'logits must not be empty')
	}
	if has_mask && allowed.len != logits.len {
		return errors.new_literal(err_invalid_input, .invalid_input, 'allowed mask length mismatch')
	}
	mut allowed_count := 0
	for i := 0; i < logits.len; i++ {
		if !math.is_finite(logits[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite logit')
		}
		if !has_mask || allowed[i] {
			allowed_count++
		}
	}
	if allowed_count == 0 {
		return errors.new_literal(err_all_masked, .invalid_input, 'all tokens are masked')
	}
	if s.cfg.strategy == .greedy {
		mut best_idx := -1
		mut best_val := 0.0
		for i := 0; i < logits.len; i++ {
			if has_mask && !allowed[i] {
				continue
			}
			if best_idx < 0 || logits[i] > best_val {
				best_idx = i
				best_val = logits[i]
			}
		}
		return tokenizer.TokenId(best_idx)
	}
	if s.scratch_handle == 0 {
		raw := c_calloc_checked(1, int(sizeof(SamplerScratch)))!
		s.scratch_handle = uint(raw)
	}
	mut sc := unsafe { &SamplerScratch(voidptr(s.scratch_handle)) }
	temp := s.cfg.temperature
	is_topk_mode := s.cfg.strategy in [.temperature_top_k, .temperature_top_k_top_p]
		&& s.cfg.top_k < allowed_count
	use_topk_heap := is_topk_mode && s.cfg.top_k < topk_introselect_min_k
	use_topk_introselect := is_topk_mode && s.cfg.top_k >= topk_introselect_min_k
	mut keep := 0
	if use_topk_heap {
		top_k := s.cfg.top_k
		sc.ensure_topk(top_k)!
		mut max_z := 0.0
		mut seen_any := false
		for i := 0; i < logits.len; i++ {
			if has_mask && !allowed[i] {
				continue
			}
			z := logits[i] / temp
			if !math.is_finite(z) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scaled logit')
			}
			if !seen_any || z > max_z {
				max_z = z
				seen_any = true
			}
		}
		mut sum_p := 0.0
		for i := 0; i < logits.len; i++ {
			if has_mask && !allowed[i] {
				continue
			}
			z := logits[i] / temp
			sum_p += math.exp(z - max_z)
		}
		if sum_p <= 0.0 || !math.is_finite(sum_p) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite softmax sum')
		}
		mut heap_len := 0
		for i := 0; i < logits.len; i++ {
			if has_mask && !allowed[i] {
				continue
			}
			z := logits[i] / temp
			if heap_len == top_k {
				root_z := unsafe { sc.buf_zs[0] }
				if math.is_finite(root_z) {
					abs_rz := math.abs(root_z)
					margin := if abs_rz > 1.0 { abs_rz * 1e-12 } else { 1e-12 }
					if z < root_z - margin {
						continue
					}
				}
			}
			p := math.exp(z - max_z) / sum_p
			if heap_len < top_k {
				unsafe {
					sc.buf_idxs[heap_len] = i
					sc.buf_probs[heap_len] = p
					sc.buf_zs[heap_len] = z
				}
				sc.heap_sift_up(heap_len)
				heap_len++
			} else if candidate_is_worse(unsafe { sc.buf_probs[0] }, unsafe { sc.buf_idxs[0] },
				p, i) {
				unsafe {
					sc.buf_idxs[0] = i
					sc.buf_probs[0] = p
					sc.buf_zs[0] = z
				}
				sc.heap_sift_down(0, top_k)
			}
		}
		// Extract min-heap (worst at root) into exact (prob desc, id asc) order in-place.
		for end := heap_len - 1; end > 0; end-- {
			unsafe {
				ti := sc.buf_idxs[0]
				tp := sc.buf_probs[0]
				tz := sc.buf_zs[0]
				sc.buf_idxs[0] = sc.buf_idxs[end]
				sc.buf_probs[0] = sc.buf_probs[end]
				sc.buf_zs[0] = sc.buf_zs[end]
				sc.buf_idxs[end] = ti
				sc.buf_probs[end] = tp
				sc.buf_zs[end] = tz
			}
			sc.heap_sift_down(0, end)
		}
		keep = heap_len
	} else if use_topk_introselect {
		top_k := s.cfg.top_k
		sc.ensure_primary(allowed_count)!
		mut k := 0
		mut max_z := 0.0
		for i := 0; i < logits.len; i++ {
			if has_mask && !allowed[i] {
				continue
			}
			z := logits[i] / temp
			if !math.is_finite(z) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scaled logit')
			}
			if k == 0 || z > max_z {
				max_z = z
			}
			unsafe {
				sc.buf_idxs[k] = i
				sc.buf_probs[k] = z
			}
			k++
		}
		mut sum_p := 0.0
		for i := 0; i < allowed_count; i++ {
			p := math.exp(unsafe { sc.buf_probs[i] } - max_z)
			unsafe {
				sc.buf_probs[i] = p
			}
			sum_p += p
		}
		if sum_p <= 0.0 || !math.is_finite(sum_p) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite softmax sum')
		}
		for i := 0; i < allowed_count; i++ {
			unsafe {
				sc.buf_probs[i] /= sum_p
			}
		}
		sc.introselect_topk(allowed_count, top_k)
		sc.introsort_range_desc(0, top_k)
		keep = top_k
	} else {
		sc.ensure_merge(allowed_count)!
		mut k := 0
		mut max_z := 0.0
		for i := 0; i < logits.len; i++ {
			if has_mask && !allowed[i] {
				continue
			}
			z := logits[i] / temp
			if !math.is_finite(z) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scaled logit')
			}
			if k == 0 || z > max_z {
				max_z = z
			}
			unsafe {
				sc.buf_idxs[k] = i
				sc.buf_probs[k] = z
			}
			k++
		}
		mut sum_p := 0.0
		for i := 0; i < allowed_count; i++ {
			p := math.exp(unsafe { sc.buf_probs[i] } - max_z)
			unsafe {
				sc.buf_probs[i] = p
			}
			sum_p += p
		}
		if sum_p <= 0.0 || !math.is_finite(sum_p) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite softmax sum')
		}
		for i := 0; i < allowed_count; i++ {
			unsafe {
				sc.buf_probs[i] /= sum_p
			}
		}
		sc.sort_candidates_desc(allowed_count)
		keep = allowed_count
		if s.cfg.strategy in [.temperature_top_k, .temperature_top_k_top_p] && s.cfg.top_k < keep {
			keep = s.cfg.top_k
		}
	}
	if s.cfg.strategy in [.temperature_top_p, .temperature_top_k_top_p] {
		mut cum := 0.0
		mut nucleus_keep := keep
		for i := 0; i < keep; i++ {
			cum += unsafe { sc.buf_probs[i] }
			if cum >= s.cfg.top_p {
				nucleus_keep = i + 1
				break
			}
		}
		keep = nucleus_keep
	}
	mut kept_sum := 0.0
	for i := 0; i < keep; i++ {
		kept_sum += unsafe { sc.buf_probs[i] }
	}
	u := s.rng.next_f64_unit() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .invalid_input, 'rng sampling failed')
	}
	target := u * kept_sum
	mut cdf := 0.0
	mut chosen := keep - 1
	for i := 0; i < keep; i++ {
		cdf += unsafe { sc.buf_probs[i] }
		if target < cdf {
			chosen = i
			break
		}
	}
	return tokenizer.TokenId(unsafe { sc.buf_idxs[chosen] })
}

fn logit_table_next_logits_fn(self voidptr, ctx &bctx.Context, step u32, history []tokenizer.TokenId, mut dst []f64) !int {
	_ = history
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded)!
	if self == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil logit table generator')
	}
	g := unsafe { &LogitTableGenerator(self) }
	if !g.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'logit table generator not initialized')
	}
	if dst.len < g.vocab_size {
		return errors.new_literal(err_invalid_input, .invalid_input, 'destination logits buffer too small')
	}
	row := g.rows[int(step) % g.rows.len]
	for i := 0; i < g.vocab_size; i++ {
		dst[i] = row[i]
	}
	return g.vocab_size
}

const max_emitted_buffer_bytes = max_int - 64

fn checked_next_emitted_cap(cur_len int, cur_cap int, add int) !(int, int) {
	if cur_len < 0 || cur_cap < 0 || add < 0 || add > max_emitted_buffer_bytes - cur_len {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'emitted_text buffer length overflow')
	}
	needed := cur_len + add
	if needed <= cur_cap {
		return needed, cur_cap
	}
	mut new_cap := if cur_cap > 0 {
		if cur_cap > max_emitted_buffer_bytes / 2 {
			max_emitted_buffer_bytes
		} else {
			cur_cap * 2
		}
	} else {
		256
	}
	if new_cap > max_emitted_buffer_bytes {
		new_cap = max_emitted_buffer_bytes
	}
	for new_cap < needed {
		if new_cap > max_emitted_buffer_bytes / 2 {
			new_cap = needed
			break
		}
		new_cap *= 2
	}
	return needed, new_cap
}

fn (mut s TokenStream) append_emitted_bytes(src []u8, n int) ! {
	if n <= 0 {
		return
	}
	needed, new_cap := checked_next_emitted_cap(s.emitted_text.len, s.emitted_text.cap, n)!
	if needed > s.emitted_text.cap {
		mut nb := []u8{len: needed, cap: new_cap}
		for i := 0; i < s.emitted_text.len; i++ {
			nb[i] = s.emitted_text[i]
		}
		for i := 0; i < n; i++ {
			nb[s.emitted_text.len + i] = src[i]
		}
		if s.emitted_text.cap > 0 {
			unsafe { s.emitted_text.free() }
		}
		s.emitted_text = nb
		return
	}
	for i := 0; i < n; i++ {
		s.emitted_text << src[i]
	}
}

fn (mut s TokenStream) release_last_lease() {
	if s.held_leases.len > 0 {
		last := s.held_leases.len - 1
		s.held_leases[last].release()
		s.held_leases.trim(last)
	}
}

fn (mut s TokenStream) next_impl(ctx &bctx.Context, allowed []bool, has_mask bool, mut budget resources.Budget) !(TokenChunk, bool) {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'token stream is not initialized')
	}
	if s.closed {
		return errors.new_literal(err_closed, .closed, 'token stream is closed')
	}
	if s.finished {
		return TokenChunk{}, false
	}
	ai.check_ctx(ctx, err_invalid_context, err_canceled, err_deadline_exceeded) or {
		code := errors.code_of(err)
		if code == err_canceled {
			s.reason = .canceled
		} else if code == err_deadline_exceeded {
			s.reason = .deadline_exceeded
		} else {
			s.reason = .provider_error
		}
		s.finished = true
		return err
	}
	if s.gen_tokens >= u64(s.opts.max_new_tokens) {
		s.reason = .max_tokens
		s.finished = true
		return TokenChunk{}, false
	}
	now_ns := ctx.clock_source().now_ns()
	if !s.has_started {
		s.start_mono_ns = now_ns
		s.has_started = true
	}
	if now_ns >= s.start_mono_ns
		&& (now_ns - s.start_mono_ns) >= s.opts.max_time_ms * u64(1_000_000) {
		s.reason = .deadline_exceeded
		s.finished = true
		return errors.new_literal(err_deadline_exceeded, .timeout, 'generation max_time_ms exceeded')
	}
	lease, acquired := budget.try_acquire(1) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		s.reason = .budget_exhausted
		s.finished = true
		if code == resources.err_closed {
			return errors.new_literal(err_closed, .closed, 'budget is closed')
		}
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token budget error')
	}
	if !acquired {
		s.reason = .budget_exhausted
		s.finished = true
		return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'token budget exhausted')
	}
	s.held_leases << lease
	mut emitted := false
	defer {
		if !emitted {
			s.release_last_lease()
		}
	}
	n_logits := s.generator.next_logits_fn(s.generator.self, ctx, s.step, s.history, mut s.logits_buf) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == err_canceled {
			s.reason = .canceled
			s.finished = true
			return errors.new_literal(err_canceled, .canceled, 'generation canceled in provider')
		}
		if code == err_deadline_exceeded {
			s.reason = .deadline_exceeded
			s.finished = true
			return errors.new_literal(err_deadline_exceeded, .timeout, 'generation deadline exceeded in provider')
		}
		s.reason = .provider_error
		s.finished = true
		return errors.new_literal(err_provider_failed, .unavailable, 'token generator failed')
	}
	if n_logits != s.generator.vocab_size {
		s.reason = .provider_error
		s.finished = true
		return errors.new_literal(err_provider_failed, .invalid_input, 'token generator returned unexpected logit count')
	}
	tok_id := if has_mask {
		s.sampler.sample_with_mask(s.logits_buf, allowed) or {
			s.reason = .provider_error
			s.finished = true
			return err
		}
	} else {
		s.sampler.sample_next(s.logits_buf) or {
			s.reason = .provider_error
			s.finished = true
			return err
		}
	}
	if s.opts.has_eos_token && tok_id == s.opts.eos_token_id {
		s.reason = .eos_token
		s.finished = true
		return TokenChunk{}, false
	}
	for sid in s.opts.stop_token_ids {
		if tok_id == sid {
			s.reason = .eos_token
			s.finished = true
			return TokenChunk{}, false
		}
	}
	mut max_l := 0.0
	mut seen_l := false
	for i := 0; i < s.logits_buf.len; i++ {
		if has_mask && !allowed[i] {
			continue
		}
		if !seen_l || s.logits_buf[i] > max_l {
			max_l = s.logits_buf[i]
			seen_l = true
		}
	}
	mut sum_exp := 0.0
	for i := 0; i < s.logits_buf.len; i++ {
		if has_mask && !allowed[i] {
			continue
		}
		sum_exp += math.exp(s.logits_buf[i] - max_l)
	}
	lp := (s.logits_buf[int(tok_id)] - max_l) - math.log(sum_exp)
	if !math.is_finite(lp) {
		s.reason = .provider_error
		s.finished = true
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite token logprob')
	}

	mut tbuf := []u8{len: 256, cap: 256}
	defer {
		if tbuf.cap > 0 {
			unsafe { tbuf.free() }
		}
	}
	tlen := s.tok.token_bytes_into(tok_id, mut tbuf) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == tokenizer.err_buffer_too_small {
			unsafe { tbuf.free() }
			tbuf = []u8{len: 4096, cap: 4096}
			n_retry := s.tok.token_bytes_into(tok_id, mut tbuf) or {
				errors.destroy_error(err)
				s.reason = .provider_error
				s.finished = true
				return errors.new_literal(err_provider_failed, .invalid_input, 'failed to decode generated token')
			}
			n_retry
		} else {
			s.reason = .provider_error
			s.finished = true
			return errors.new_literal(err_provider_failed, .invalid_input, 'failed to decode generated token')
		}
	}
	s.append_emitted_bytes(tbuf, tlen) or {
		s.reason = .provider_error
		s.finished = true
		return err
	}
	for seq in s.opts.stop_sequences {
		if bytes_contains_str(s.emitted_text, seq) {
			s.reason = .stop_sequence
			s.finished = true
			return TokenChunk{}, false
		}
	}
	tok_str := if tlen == 0 { '' } else { tbuf[..tlen].bytestr() }
	s.history << tok_id
	s.gen_tokens++
	idx := s.step
	s.step++
	emitted = true
	return TokenChunk{
		token_id: tok_id
		text:     tok_str
		index:    idx
		logprob:  lp
		is_final: false
		owned:    true
	}, true
}

// guarantees_cross_hardware_determinism reports false: reproducibility is conditioned on hardware/provider.
pub fn guarantees_cross_hardware_determinism() bool {
	return false
}

// validate verifies SamplerConfig strategy, finite positive temperature, top_k/top_p bounds, and RNG algo.
pub fn (c SamplerConfig) validate() ! {
	if c.strategy == .unset || c.rng_algo == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'sampler strategy and rng_algo must not be unset')
	}
	if !math.is_finite(c.repetition_penalty) || c.repetition_penalty < 1.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'repetition_penalty must be finite and >= 1.0')
	}
	if c.strategy != .greedy {
		if !math.is_finite(c.temperature) || c.temperature <= 0.0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'temperature must be finite and positive')
		}
		if c.strategy in [.temperature_top_k, .temperature_top_k_top_p] && c.top_k <= 0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'top_k must be positive')
		}
		if c.strategy in [.temperature_top_p, .temperature_top_k_top_p]
			&& (!math.is_finite(c.top_p) || c.top_p <= 0.0 || c.top_p > 1.0) {
			return errors.new_literal(err_invalid_config, .invalid_input, 'top_p must be finite in (0.0, 1.0]')
		}
	}
}

// new_sampler constructs a conditioned deterministic Sampler from SamplerConfig.
pub fn new_sampler(cfg SamplerConfig) !Sampler {
	cfg.validate()!
	rng := random.seeded(random.seed_from_u64(cfg.seed), cfg.rng_algo) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to seed sampler rng')
	}
	return Sampler{
		initialized: true
		cfg:         cfg
		rng:         rng
	}
}

// is_valid reports whether Sampler is initialized.
pub fn (s &Sampler) is_valid() bool {
	return s.initialized
}

// clone returns an independent Sampler copy with the same config and PRNG state
// and its own lazily allocated scratch storage (or an uninitialized Sampler if !s.initialized).
pub fn (s Sampler) clone() Sampler {
	if !s.initialized {
		return Sampler{}
	}
	return Sampler{
		initialized:    true
		cfg:            s.cfg
		rng:            s.rng
		scratch_handle: 0
	}
}

// sample_next selects a TokenId from finite logits according to SamplerConfig.
pub fn (mut s Sampler) sample_next(logits []f64) !tokenizer.TokenId {
	return s.sample_impl(logits, []bool{}, false)
}

// sample_with_mask selects a TokenId restricted to indices where allowed[i] == true.
pub fn (mut s Sampler) sample_with_mask(logits []f64, allowed []bool) !tokenizer.TokenId {
	return s.sample_impl(logits, allowed, true)
}

// destroy releases Sampler scratch buffers and resets state idempotently under -gc none.
pub fn (mut s Sampler) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	if s.scratch_handle != 0 {
		mut sc := unsafe { &SamplerScratch(voidptr(s.scratch_handle)) }
		sc.free_buffers()
		unsafe { C.free(voidptr(s.scratch_handle)) }
		s.scratch_handle = 0
	}
	s = Sampler{}
}

// validate verifies GenerationOptions token/time/buffer ceilings and embedded SamplerConfig.
pub fn (o GenerationOptions) validate() ! {
	if o.max_new_tokens == 0 || o.max_prompt_tokens == 0 || o.max_time_ms == 0
		|| o.stream_buffer_cap <= 0 || o.stream_buffer_cap > max_emitted_buffer_bytes {
		return errors.new_literal(err_invalid_config, .invalid_input, 'generation options require positive limits')
	}
	if o.max_time_ms > max_u64 / u64(1_000_000) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_time_ms overflows nanoseconds')
	}
	o.sampler.validate()!
}

// destroy releases owned TokenChunk text idempotently under -gc none.
pub fn (mut c TokenChunk) destroy() {
	if !c.owned {
		return
	}
	c.owned = false
	free_str_owned(c.text)
	c = TokenChunk{}
}

// validate checks TokenGeneratorRef function pointer, vocab_size, and provider_id.
pub fn (g TokenGeneratorRef) validate() ! {
	if g.self == unsafe { nil } || g.next_logits_fn == unsafe { nil } || g.vocab_size <= 0
		|| !ai.is_safe_id(g.provider_id) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid token generator ref')
	}
}

// new_logit_table_generator builds a deterministic pure-V generator from scripted logit rows.
pub fn new_logit_table_generator(rows [][]f64, vocab_size int, provider_id string) !LogitTableGenerator {
	if rows.len == 0 || vocab_size <= 0 || !ai.is_safe_id(provider_id) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid logit table generator config')
	}
	for row in rows {
		if row.len != vocab_size {
			return errors.new_literal(err_invalid_config, .invalid_input, 'logit row length does not match vocab_size')
		}
		for v in row {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite logit in table')
			}
		}
	}
	mut cloned_rows := [][]f64{len: rows.len, cap: rows.len}
	for i := 0; i < rows.len; i++ {
		mut r := []f64{len: vocab_size, cap: vocab_size}
		for j := 0; j < vocab_size; j++ {
			r[j] = rows[i][j]
		}
		cloned_rows[i] = r
	}
	return LogitTableGenerator{
		initialized: true
		rows:        cloned_rows
		vocab_size:  vocab_size
		provider_id: clone_str_owned(provider_id)
	}
}

// logit_table_generator_ref returns a non-Result borrowed TokenGeneratorRef pointing to g (g must outlive TokenStream).
pub fn logit_table_generator_ref(g &LogitTableGenerator) TokenGeneratorRef {
	return TokenGeneratorRef{
		self:           voidptr(g)
		next_logits_fn: logit_table_next_logits_fn
		vocab_size:     g.vocab_size
		provider_id:    g.provider_id
	}
}

// destroy releases scripted logit rows idempotently under -gc none.
pub fn (mut g LogitTableGenerator) destroy() {
	if !g.initialized {
		return
	}
	g.initialized = false
	for row in g.rows {
		if row.cap > 0 {
			unsafe { row.free() }
		}
	}
	if g.rows.cap > 0 {
		unsafe { g.rows.free() }
	}
	free_str_owned(g.provider_id)
	g = LogitTableGenerator{}
}

// new_token_stream creates a pull-based TokenStream borrowing tok and generator.
pub fn new_token_stream(prompt_ids []tokenizer.TokenId, tok &tokenizer.Tokenizer, generator TokenGeneratorRef, opts GenerationOptions) !TokenStream {
	if tok == unsafe { nil } || !tok.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'tokenizer is not initialized')
	}
	generator.validate()!
	opts.validate()!
	if prompt_ids.len == 0 || u64(prompt_ids.len) > u64(opts.max_prompt_tokens) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'prompt_ids length invalid or exceeds max_prompt_tokens')
	}
	total_hist := u64(prompt_ids.len) + u64(opts.max_new_tokens)
	if total_hist > u64(max_int) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'history capacity overflow')
	}
	mut sampler := new_sampler(opts.sampler)!
	mut stop_ids := []tokenizer.TokenId{len: opts.stop_token_ids.len, cap: opts.stop_token_ids.len}
	for i := 0; i < opts.stop_token_ids.len; i++ {
		stop_ids[i] = opts.stop_token_ids[i]
	}
	mut stop_seqs := []string{len: opts.stop_sequences.len, cap: opts.stop_sequences.len}
	for i := 0; i < opts.stop_sequences.len; i++ {
		stop_seqs[i] = clone_str_owned(opts.stop_sequences[i])
	}
	hist_cap := int(if total_hist > 1024 { u64(1024) } else { total_hist })
	mut history := []tokenizer.TokenId{cap: hist_cap}
	unsafe { history.flags.set(.noslices) }
	for id in prompt_ids {
		history << id
	}
	lease_cap := int(if u64(opts.max_new_tokens) > 1024 {
		u64(1024)
	} else {
		u64(opts.max_new_tokens)
	})
	mut held_leases := []resources.Lease{cap: lease_cap}
	unsafe { held_leases.flags.set(.noslices) }
	logits_buf := []f64{len: generator.vocab_size, cap: generator.vocab_size}
	emitted_text := []u8{cap: opts.stream_buffer_cap}
	cloned_opts := GenerationOptions{
		max_new_tokens:    opts.max_new_tokens
		max_prompt_tokens: opts.max_prompt_tokens
		max_time_ms:       opts.max_time_ms
		eos_token_id:      opts.eos_token_id
		has_eos_token:     opts.has_eos_token
		stop_token_ids:    stop_ids
		stop_sequences:    stop_seqs
		sampler:           opts.sampler
		stream_buffer_cap: opts.stream_buffer_cap
	}
	return TokenStream{
		initialized:   true
		closed:        false
		finished:      false
		reason:        .running
		opts:          cloned_opts
		sampler:       sampler
		generator:     generator
		tok:           unsafe { tok }
		history:       history
		logits_buf:    logits_buf
		emitted_text:  emitted_text
		held_leases:   held_leases
		prompt_tokens: u64(prompt_ids.len)
		gen_tokens:    0
		step:          0
	}
}

// is_valid reports whether TokenStream is initialized.
pub fn (s &TokenStream) is_valid() bool {
	return s.initialized
}

// next advances the stream by one token, checking ctx cancellation/deadline and budget.
// Returns (chunk, true) on emitted token or (TokenChunk{}, false) on normal stop.
pub fn (mut s TokenStream) next(ctx &bctx.Context, mut budget resources.Budget) !(TokenChunk, bool) {
	return s.next_impl(ctx, []bool{}, false, mut budget)
}

// next_masked advances the stream by one token restricted to indices where allowed[i] == true.
pub fn (mut s TokenStream) next_masked(ctx &bctx.Context, allowed []bool, mut budget resources.Budget) !(TokenChunk, bool) {
	return s.next_impl(ctx, allowed, true, mut budget)
}

// stop_reason returns the current or terminal StopReason of TokenStream.
pub fn (s &TokenStream) stop_reason() StopReason {
	return s.reason
}

// usage returns cumulative prompt and completion TokenUsage for TokenStream.
pub fn (s &TokenStream) usage() !ai.TokenUsage {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'token stream is not initialized')
	}
	return ai.new_token_usage(s.prompt_tokens, s.gen_tokens, 0, resources.unavailable_cost())
}

// close terminates TokenStream cleanly so subsequent next() calls return err_closed.
pub fn (mut s TokenStream) close() {
	s.closed = true
	for i := 0; i < s.held_leases.len; i++ {
		s.held_leases[i].release()
	}
	s.held_leases.clear()
}

// destroy releases TokenStream internal buffers idempotently under -gc none.
pub fn (mut s TokenStream) destroy() {
	if !s.initialized {
		return
	}
	s.initialized = false
	s.closed = true
	for i := 0; i < s.held_leases.len; i++ {
		s.held_leases[i].release()
	}
	if s.held_leases.cap > 0 {
		unsafe { s.held_leases.free() }
	}
	s.sampler.destroy()
	if s.opts.stop_token_ids.cap > 0 {
		unsafe { s.opts.stop_token_ids.free() }
	}
	if s.opts.stop_sequences.cap > 0 {
		unsafe { s.opts.stop_sequences.free() }
	}
	if s.history.cap > 0 {
		unsafe { s.history.free() }
	}
	if s.logits_buf.cap > 0 {
		unsafe { s.logits_buf.free() }
	}
	if s.emitted_text.cap > 0 {
		unsafe { s.emitted_text.free() }
	}
	s.tok = unsafe { nil }
	s = TokenStream{}
}
