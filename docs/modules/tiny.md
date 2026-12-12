# Module Specification — `ai.tiny`

- **Catalog surface:** `ai.tiny` (P2)
- **Layer:** 2 (`tiny/`)
- **Error range:** `151900..151999`
- **Runtime imports:** `ai`, `ai.models`, `base.errors`, `embedded.staticmem`, `inspect`, `kernels`, `math`, `memory`, `tensor`, `tensor.quantized`

## Responsibilities

MCU/TinyML quantized inference profile and bounded static-memory arena backed
by `embedded.staticmem` and `tensor.quantized`, with explicit RAM/flash/energy/
quantization-error reporting and zero implicit desktop tensor compatibility.

## Public API

- Honest boundary predicates: `is_desktop_tensor_compatible() == false`, `uses_dynamic_heap_during_eval() == false`
- `TinyOpKind` (`.unset`, `.dense_i8`, `.relu_i8`, `.quantize_f32_to_i8`, `.dequantize_i8_to_f32`)
- `FallbackPolicy` (`.unset`, `.fail_closed`, `.offload_to_edge`, `.safe_default_output`)
- `ModelProfile` (`validate() !`), `TinyReport`
- `TensorArena` (`new_tensor_arena(region staticmem.MemoryRegion, alignment u64) !TensorArena`, `alloc_bytes`, `peak_ram_bytes`, `capacity_bytes`, `reset`, `destroy`)
- `TinyRuntime` (`new_tiny_runtime(profile ModelProfile, region staticmem.MemoryRegion, weights_i8 []i8, biases_i32 []i32, input_len int, output_len int, shift_bits u8, apply_relu bool) !TinyRuntime`, `evaluate_i8_into(input []i8, mut dst []i8) !TinyReport`, `destroy`)

## Invariants & Ownership

- Fails closed if `profile.required_arena_bytes > region.size_bytes()`, if required ops are not declared in `profile.supported_ops`, or if `region` lacks read/write access.
- `evaluate_i8_into` uses exact widened `i64` integer multiply-accumulate with saturating `i8` clamping, zero dynamic heap allocation during inference, and leaves `dst` unchanged on error.
