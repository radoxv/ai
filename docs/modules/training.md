# Module Specification — `ai.training`

- **Catalog surface:** `ai.training` (P2)
- **Layer:** 2 (`training/`)
- **Error range:** `151300..151399`
- **Runtime imports:** `ai`, `ai.models`, `base.context as bctx`, `base.errors`, `compute`, `inspect`, `kernels`, `linalg.autodiff`, `math`, `memory`, `security.primitives`, `tensor`

## Responsibilities

Training and fine-tuning job governance without building a full DL framework
from scratch: leak-free train/val/test split verification, SHA-256 checkpoints,
base-model- and license-bound LoRA-style `AdapterWeights`, external
`TrainerProviderRef`, and a deterministic pure-V reference linear adapter step
backed by `linalg.autodiff`.

## Public API

- Honest boundary predicate: `guarantees_cross_hardware_reproducibility() == false`
- `OptimizerKind`, `PrecisionPolicy`, `OptimizerSpec` (`validate() !`)
- `DatasetSplitSpec` (`validate() !` — enforces zero ID overlap between train, val, and test)
- `AdapterWeights` (`new_adapter_weights`, `verify_compatible(manifest &models.Manifest) !`, `destroy`)
- `TrainingCheckpoint` (`verify_integrity(expected_base inspect.Digest) !`)
- `TrainingConfig` (`validate() !`), `TrainingStepReport`
- `TrainerStepFn`, `TrainerProviderRef` (`validate() !`)
- `fit_reference_linear_step(ctx &bctx.Context, x []f64, target f64, mut weights []f64, opt OptimizerSpec, nan_policy kernels.NanPolicy) !TrainingStepReport` (pure-V `linalg.autodiff.Dual` gradient step!)
- `make_checkpoint(cfg TrainingConfig, step u64, epoch u32, loss f64, weights []f64) !TrainingCheckpoint`

## Invariants & Ownership

- Rejects overlapping train/val/test split IDs, non-finite learning rates or inputs, invalid optimizer parameters, and checkpoints whose digest or `base_model_digest` does not match.
- `AdapterWeights.verify_compatible` fails closed if `base_model_digest` differs from the target `models.Manifest` or if license class mismatches.
- `AdapterWeights` owns its `tensor.Tensor[f64]` matrices and releases them idempotently in `destroy()`.
