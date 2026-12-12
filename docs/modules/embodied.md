# Module Specification — `ai.embodied`

- **Catalog surface:** `ai.embodied` (P2)
- **Layer:** 2 (`embodied/`)
- **Error range:** `151400..151499`
- **Runtime imports:** `ai`, `ai.guard`, `base.errors`, `inspect`, `math`, `observe`

## Responsibilities

Read-only interface between AI reasoning and physical observations: freshness-
and bounds-checked `WorldContext`, untrusted `ActionProposal` descriptions, and
safety-envelope `EvaluationReport`s with zero physical actuator authority.

## Public API

- Honest boundary predicates: `has_actuator_authority() == false`, `auto_executes_physical_commands() == false`
- `ClockDomain`, `ProposalVerdict`
- `ObservationLimits` (`validate() !`), `SafetyEnvelope` (`validate() !`)
- `WorldContext` (`validate() !`)
- `ActionProposal` (`validate() !` — always `.model_output` untrusted!)
- `EvaluationReport` (`requires_external_controller_approval` is always `true`)
- `evaluate_proposal(world &WorldContext, proposal &ActionProposal, now_ns u64, expected_domain ClockDomain, obs_limits ObservationLimits, envelope SafetyEnvelope) !EvaluationReport`

## Invariants & Ownership

- Rejects stale sensor observations (`now_ns - observed_at_ns > max_age_ns`), backward timestamps (`now_ns < observed_at_ns`), NaN/Inf state or target values, and proposals claiming trusted authority or exceeding safety-envelope bounds.
- An accepted proposal produces `.accepted_for_review` with `requires_external_controller_approval == true`; this module never issues device commands.
