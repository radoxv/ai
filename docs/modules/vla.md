# Module Specification — `ai.vla`

- **Catalog surface:** `ai.vla` (P2)
- **Layer:** 3 (`vla/`)
- **Error range:** `152000..152099`
- **Runtime imports:** `ai`, `ai.embodied`, `ai.models`, `ai.multimodal`, `base.context as bctx`, `base.errors`, `inspect`, `kernels`, `kernels.stats`, `math`, `tensor`

## Responsibilities

Offline Vision-Language-Action (VLA) evaluation adapter binding `ai.models`,
`ai.multimodal`, and `ai.embodied` to score untrusted action proposals against
recorded ground-truth trajectories with zero automatic physical execution.

## Public API

- Honest boundary predicates: `allows_automatic_physical_execution() == false`, `is_offline_evaluation_only() == true`
- `ObservationBatch` (`validate() !`, `len`, `destroy`)
- `VlaInferFn`, `VlaProviderRef` (`validate() !`)
- `ProposalReport` (`proposals_untrusted` is always `true`, `physical_execution_performed` is always `false`)
- `evaluate_offline(ctx &bctx.Context, batch &ObservationBatch, ground_truth [][]f64, eval_now_ns u64, expected_domain embodied.ClockDomain, obs_limits embodied.ObservationLimits, envelope embodied.SafetyEnvelope, provider VlaProviderRef) !ProposalReport`

## Invariants & Ownership

- Every proposal returned by `VlaProviderRef` is evaluated through `embodied.evaluate_proposal` against `envelope` and checked for NaN/Inf and shape agreement against `ground_truth`.
- Rejects mismatched batch/timestamp/ground-truth lengths or invalid model/dataset digests fail-closed.
- Never dispatches commands to physical hardware (`physical_execution_performed == false`).
