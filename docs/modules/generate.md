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
- `SamplerConfig` (`validate() !`), `Sampler` (`new_sampler`, `sample_next`, `sample_with_mask`, `destroy`)
- `GenerationOptions` (`validate() !`)
- `TokenChunk`, `NextLogitsFn`, `TokenGeneratorRef` (`validate() !`)
- `LogitTableGenerator` (deterministic pure-V reference generator; `new_logit_table_generator`, `logit_table_generator_ref`, `destroy`)
- `TokenStream` (`new_token_stream`, `next(ctx &bctx.Context, mut budget resources.Budget) !(TokenChunk, bool)`, `next_masked`, `stop_reason`, `usage`, `close`, `destroy`)

## Invariants & Ownership

- Rejects NaN/Inf logits, invalid temperature (`<= 0` in stochastic modes), invalid `top_p` (`<= 0` or `> 1`), and invalid `top_k`.
- `sample_with_mask` never emits a token whose mask entry is `false` (fails closed if all entries are masked out).
- `TokenStream.next` strictly distinguishes normal EOS/stop (`ok == false` with `stop_reason()`) from cancellation/deadline/provider errors.
- Conditioned reproducibility holds only for the same seed, RNG algorithm, provider version, and hardware; cross-hardware determinism is explicitly not guaranteed.
