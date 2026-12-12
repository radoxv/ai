# Module Specification — `ai.multimodal`

- **Catalog surface:** `ai.multimodal` (P2)
- **Layer:** 1 (`multimodal/`)
- **Error range:** `150500..150599`
- **Runtime imports:** `ai`, `app.media`, `base.errors`, `kernels`, `math`, `memory`, `tensor`

## Responsibilities

Bounded, versioned image and audio preprocessing into `tensor.Tensor[f64]`
batches over `app.media` frames with explicit decompression-bomb ceilings and
preserved timestamps and coordinate metadata.

## Public API

- `Modality`, `ResizeMode`, `NormalizeParams` (`validate() !`)
- `TransformSpec` (`validate() !`), `MediaLimits` (`validate() !`)
- `AudioWindow` (`validate() !`, `sample_count`, `duration_ns`, `destroy`)
- `InputBatch` (`is_valid`, `batch_size`, `tensor_view`, `timestamp_at`, `transform_version`, `destroy`)
- `check_decompression_bomb(compressed_bytes u64, decoded_bytes u64, limits MediaLimits) !`
- `prepare_image_batch(frames []&media.Frame, timestamps_ns []i64, compressed_bytes []u64, transform TransformSpec, limits MediaLimits, provenance ai.ProvenanceTag) !InputBatch`
- `prepare_audio_window(spec media.AudioSpec, samples []f32, pts_ns i64, compressed_bytes u64, limits MediaLimits, provenance ai.ProvenanceTag) !AudioWindow`

## Invariants & Ownership

- Rejects zero/negative dimensions, NaN/Inf normalization parameters or samples, compressed/decoded byte overflows, and decompression expansion ratios exceeding `max_expansion_ratio`.
- Preserves exact per-frame timestamps (`timestamps_ns`), source dimensions, and `transform.version`, and tags prepared batches with untrusted provenance.
- `InputBatch` and `AudioWindow` own their buffers and release them idempotently via `destroy()`.
