# Module Specification — `ai.generate`

- **Catalog surface:** `ai.generate` (P1)
- **Layer:** 2 (`generate/`)
- **Error range:** `150800..150899`
- **Runtime imports:** `ai`, `ai.models`, `ai.tokenizer`, `base.context as bctx`, `base.errors`, `base.resources`, `kernels`, `kernels.random`, `math`, `observe`

## Responsibilities

Pull-based streaming token generation with explicit backpressure, cancellation,
budget and stop-reason distinction, and conditioned deterministic sampling over
`kernels.random`.

## Public API

- Honest boundary predicate: `guarantees_cross_hardware_determinism() == false`
- `StopReason` (`.unset`, `.eos_token`, `.max_tokens`, `.stop_sequence`, `.canceled`, `.deadline_exceeded`, `.budget_exhausted`, `.provider_error`)
- `SamplingStrategy` (`.unset`, `.greedy`, `.temperature_top_k`, `.temperature_top_p`, `.temperature_top_k_top_p`)
- `SamplerConfig` (`validate() !`), `Sampler` (`new_sampler`, `clone`, `sample_next`, `sample_with_mask`, `destroy`)
- `GenerationOptions` (`validate() !`)
- `TokenChunk`, `NextLogitsFn`, `TokenGeneratorRef` (`validate() !`)
- `LogitTableGenerator` (deterministic pure-V reference generator; `new_logit_table_generator`, `logit_table_generator_ref`, `destroy`)
- `TokenStream` (`new_token_stream`, `next(ctx &bctx.Context, mut budget resources.Budget) !(TokenChunk, bool)`, `next_masked`, `stop_reason`, `usage`, `close`, `destroy`)

## Invariants & Ownership

- Rejects NaN/Inf logits (including positive and negative scaled-logit division overflows `logit / temperature`), invalid temperature (`<= 0` in stochastic modes), invalid `top_p` (`<= 0` or `> 1`), and invalid `top_k` without advancing PRNG state.
- Stochastic `Sampler` adapts across three internal paths over reusable C-backed scratch buffers released idempotently in `Sampler.destroy()`: a bounded `O(k)` min-heap (`O(V log k + k log k)`, `O(k)` scratch) for `top_k < 512`, in-place introselect + prefix introsort (with worst-case heapsort fallback and `O(V)` primary-only scratch—half the footprint of merge sort, trading `O(k)` heap scratch for `O(V)` primary buffers once `top_k >= 512`) for `512 <= top_k < allowed_count`, and bottom-up hybrid merge sort (cutoff 20) for full-vocabulary sorting (`.temperature_top_p` or `top_k >= allowed_count`), preserving 100% bit-exact normalized-probability ordering `(prob desc, id asc)` and PRNG cadence. Call `Sampler.destroy()` under both default GC and `-gc none`; use `Sampler.clone()` instead of shallow copies.
- `sample_with_mask` never emits a token whose mask entry is `false` (fails closed if all entries are masked out).
- `TokenStream.next` strictly distinguishes normal EOS/stop (`ok == false` with `stop_reason()`) from cancellation/deadline/provider errors.
- Conditioned reproducibility holds only for the same seed, RNG algorithm, provider version, and hardware; cross-hardware determinism is explicitly not guaranteed.
