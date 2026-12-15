# Module Specification — `ai.inference`

- **Catalog surface:** `inference` (P1)
- **Layer:** 2 (`inference/`)
- **Error range:** `150700..150799`
- **Runtime imports:** `ai`, `ai.models`, `base.context as bctx`, `base.errors`, `base.resources`, `compute`, `kernels`, `linalg`, `math`, `memory`, `tensor`, `time`

## Responsibilities

Local tensor-in / tensor-out inference sessions with explicit shape, dtype,
device, precision, NaN policy, single-owner budget lease lifetime, clamped
deadline execution, zero-clone strided finiteness scanning, and zero-copy
borrowed input bindings. Distinct from streaming token generation (`ai.generate`).

## Public API

- Honest boundary predicate: `has_builtin_onnx_runtime() == false`
- `PrecisionMode`, `InferenceOptions` (`validate() !` — rejects `timeout_ms == 0` or `> max_i64 / 1_000_000`)
- `TensorInput` (`bind_view(name string, view tensor.TensorView[f64]) !TensorInput`, `is_valid`)
- `TensorOutput` (`is_valid`, `view`, `reserved_bytes`, `model_ref`, `bytes_used`, `destroy`)
- `ProviderRunFn`, `InferenceProviderRef` (`validate() !`; binds `loaded_artifact_digest`)
- `LinearModelProvider` (pure-V deterministic CPU `f64` `y = W * x + b` reference provider; `new_linear_provider`, `linear_provider_ref`, `destroy`)
- `Session` (`new_session`, `new_session_from_registry`, `run`, `run_owned`, `run_into`, `run_timed`, `run_into_timed`, `close`, `destroy`)

## Invariants & Ownership

- `new_session` verifies manifest policy/digest compatibility and validates `InferenceOptions` fail-closed.
- `TensorInput` borrows caller-owned `tensor.TensorView[f64]` without copying; the caller must keep backing tensors alive across `session.run*`.
- `run_owned` and `run_timed` transfer a single-owner `base.resources.Lease` (exact logical `numel * 8` bytes via `tensor.zeros`, never double-charged with `tensor.zeros_with_budget`) to `TensorOutput`; while alive, each leased `TensorOutput` holds both byte quota and one active lease slot on `Budget` (exhausting `max_active_leases` fails closed with `err_budget_exceeded`), and `reserved_bytes()` reports the active quota until idempotent `TensorOutput.destroy()`. Empty outputs (`numel == 0`) succeed without calling `budget.acquire(0)`.
- `inference/finite_scan.v` verifies finiteness without O(N) clones across rank-0 scalars, empty dims, transposed 3D/4D+ views, negative-stride flipped views, and zero-stride broadcast views with periodic cooperative `bctx.Context` checks.
- All `Session.run*` entrypoints enforce CPU residency (`opts.device.is_cpu()`), input/output `f64` `dtype`, explicit `order`, and `precision` compatibility before allocation/provider dispatch (`err_dtype_mismatch = 150706`), and recheck `ctx` immediately before provider dispatch and as the pre-commit boundary before `copy_into` or return (`err_deadline_exceeded = 150712`). `run_timed` and `run_into_timed` clamp `s.opts.timeout_ms` to parent's deadline via `bctx.with_timeout`. Deadlines are cooperative pre-entry / in-loop / pre-commit checks; synchronous blocking providers that ignore `ctx` cannot be forcibly preempted mid-call, and once `copy_into` starts it completes atomically.
- `Session`, `LinearModelProvider`, and `TensorOutput` expose idempotent `destroy()`.
