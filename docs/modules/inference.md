# Module Specification — `ai.inference`

- **Catalog surface:** `inference` (P1)
- **Layer:** 2 (`inference/`)
- **Error range:** `150700..150799`
- **Runtime imports:** `ai`, `ai.models`, `base.context as bctx`, `base.errors`, `base.resources`, `compute`, `kernels`, `linalg`, `math`, `memory`, `tensor`

## Responsibilities

Local tensor-in / tensor-out inference sessions with explicit shape, dtype,
device, precision, NaN policy, budget enforcement, and zero-copy borrowed input
bindings. Distinct from streaming token generation (`ai.generate`).

## Public API

- Honest boundary predicate: `has_builtin_onnx_runtime() == false`
- `PrecisionMode`, `InferenceOptions` (`validate() !`)
- `TensorInput` (`bind_view(name string, view tensor.TensorView[f64]) !TensorInput`, `is_valid`)
- `TensorOutput` (`is_valid`, `view`, `model_ref`, `bytes_used`, `destroy`)
- `ProviderRunFn`, `InferenceProviderRef` (`validate() !`; binds `loaded_artifact_digest`)
- `LinearModelProvider` (pure-V deterministic `y = W * x + b` reference provider; `new_linear_provider`, `linear_provider_ref`, `destroy`)
- `Session` (`new_session`, `new_session_from_registry`, `run`, `run_into`, `close`, `destroy`)

## Invariants & Ownership

- `new_session` verifies manifest policy/digest compatibility and validates `InferenceOptions` fail-closed.
- `TensorInput` borrows caller-owned `tensor.TensorView[f64]` without copying; the caller must keep backing tensors alive across `session.run(...)`.
- `run` checks `bctx.Context` cancellation/deadline, validates input names/shapes/NaN policy against `Manifest.inputs`, enforces `resources.Budget` memory ceiling, and leaves caller outputs unchanged on error.
- `Session`, `LinearModelProvider`, and `TensorOutput` expose idempotent `destroy()`.
