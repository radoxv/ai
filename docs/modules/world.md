# Module Specification — `ai.world`

- **Catalog surface:** `ai.world` (P2)
- **Layer:** 3 (`world/`)
- **Error range:** `152100..152199`
- **Runtime imports:** `ai`, `ai.embodied`, `ai.models`, `base.context as bctx`, `base.errors`, `inspect`, `kernels`, `kernels.stats`, `math`

## Responsibilities

Offline world-model evaluation and simulation adapter producing trajectory
predictions with mandatory positive uncertainty bounds, explicit synthetic vs
recorded provenance, and RMSE / calibration-coverage metrics.

## Public API

- Honest boundary predicates: `predictions_are_observed_facts() == false`, `is_offline_simulation_only() == true`
- `ScenarioSource` (`.unset`, `.recorded_real`, `.synthetic_sim`)
- `WorldModelSpec` (`validate() !`), `Scenario` (`validate() !`)
- `PredictedStep` (`new_predicted_step`, `is_fact` is always `false`, `destroy`), `PredictedStepView`
- `WorldStepFn`, `WorldModelProviderRef` (`validate() !`)
- `LinearWorldModel` (pure-V deterministic state-space reference world model; `new_linear_world_model`, `linear_world_model_ref`)
- `PredictionReport` (`predictions_are_facts` is always `false`, `step_count`, `step_at`, `destroy`)
- `evaluate_scenario(ctx &bctx.Context, spec WorldModelSpec, scenario &Scenario, provider WorldModelProviderRef) !PredictionReport`

## Invariants & Ownership

- Every predicted step must supply strictly positive finite `std_dev` and `uncertainty_radius`; zero or negative uncertainty fails closed (`err_invalid_uncertainty`).
- Every step and report sets `is_fact = false` / `predictions_are_facts = false` so model predictions are never conflated with observed physical facts.
- `PredictionReport` owns its step vectors and releases them idempotently via `destroy()`.
