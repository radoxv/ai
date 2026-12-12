# ai

[![CI](https://github.com/radoxv/ai/actions/workflows/ci.yml/badge.svg)](https://github.com/radoxv/ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![22 modules](https://img.shields.io/badge/modules-22-2ea44f.svg)](#modules)
[![GitHub Sponsors](https://github.com/sponsors/rad-ox)](https://github.com/sponsors/rad-ox)

Explicit-policy AI inference, generation, evaluation, guardrail, and agent
orchestration library for **V**: verified local model manifests and registries,
Unicode-aware tokenization with streaming UTF-8 detokenization, local tensor
inference sessions, streaming token generation and sampling, bounded
schema-constrained structured output, tenant-isolated paged KV cache,
continuous-batching serving scheduler with SLO quantiles, pre-filter-authorized
hybrid retrieval, leakage-checked evaluation with `riskweir` `neutral` JSONL
export, out-of-model data/control separation guardrails, schema-validated typed
tool calling, journaled replayable runs, declarative skill catalogs, bounded
agent orchestration, decompression-bomb-bounded multimodal preprocessing,
reference/adapter training, privacy-first edge routing, static-arena TinyML,
and offline embodied, VLA, and world-model evaluation adapters.

- **Mechanism strictly separated from policy:** zero values and `.unset` enum
  discriminants fail closed across every configuration, limit, policy, manifest,
  sampler, grammar, lease, and routing rule. Rejected calls never partially
  mutate state.
- **Authority separated from AI:** model outputs, retrieved chunks, tool
  responses, and sensor observations remain untrusted data and can never grant
  authority, bypass `ai.guard` or `security.capabilities`, execute raw shell
  strings, or trigger automatic physical actuation. Operational approvals and
  receipts belong to the runtime security/AI domain—never to DRIFT behavioral
  approval or release gating.
- **Progressive dogfooding, zero duplication:** directly reuses `base.context`,
  `base.clock`, `base.errors`, `base.resources`, `base.validate`, `memory`,
  `memory.pool`, `kernels`, `kernels.random`, `kernels.stats`, `codec`,
  `codec.json`, `codec.schema`, `codec.text`, `collections.bitset`,
  `collections.slots`, `storage.journal`, `storage.pages`, `check`, `state`,
  `inspect`, `observe`, `search`, `search.analyzer`, `search.fulltext`,
  `search.vector`, `security`, `security.capabilities`, `security.primitives`,
  `security.sandbox`, `app.media`, `tensor`, `tensor.quantized`, `compute`,
  `embedded.staticmem`, `linalg`, and `linalg.autodiff`.
- **Honest guarantee boundaries:**
  - `ai` provides the shared monotonic taint/provenance lattice and token-usage
    accounting (`has_ambient_authority() == false`,
    `has_physical_actuation_authority() == false`,
    `is_drift_release_gate() == false`,
    `guarantees_cross_hardware_determinism() == false`).
  - `ai.models` verifies SHA-256 digests, license allowlists, quantization, and
    tokenizer compatibility strictly before admitting a model into the local
    registry.
  - `ai.tokenizer` enforces collision-free special tokens, explicit byte vs
    codepoint `OffsetUnit`s, and partial-UTF-8 buffering in `StreamDecoder`.
  - `ai.inference` executes explicit tensor-in / tensor-out inference behind
    `InferenceProviderRef` (with a pure-V deterministic linear reference
    provider; no bundled ONNX/llama.cpp C FFI runtime).
  - `ai.generate` exposes pull-based `TokenStream`s with backpressure,
    cancellation, distinct `StopReason`s, and conditioned same-hardware PRNG
    reproducibility (never cross-hardware determinism).
  - `ai.structured` compiles bounded finite subsets of `codec.schema.Schema`
    into grammars and separates structural violations from semantic violations
    (`syntactic_validity_implies_semantic_truth() == false`).
  - `ai.kvcache` (catalog surface `ai.cache`, renamed to avoid `vlib/cache`
    shadowing) isolates prefixes by `(tenant_id, model_digest, tokenizer_digest,
    quantization)` with single-release generational `CacheLease`s.
  - `ai.serving` enforces bounded admission, continuous batching fairness,
    guaranteed KV lease release on finish or cancel, and TTFT/TPOT quantile
    reporting via `kernels.stats.QuantileSketch`.
  - `ai.retrieval` enforces caller-supplied `collections.bitset.Bitmap` access
    filters before ranking or output and tags every returned `Citation` as
    untrusted `.retrieved_document`.
  - `ai.eval` detects train/eval split leakage, computes statistical confidence
    intervals, excludes secrets from redacted traces, and exports strict
    pure-V `neutral` JSONL rows compatible with `plumbline/riskweir`
    (`ingest --adapter neutral`) with zero runtime dependency on `plumbline`.
  - `ai.guard` enforces data/control separation, default-deny egress allowlists,
    non-replayable parameter-bound approvals, and immediate permit revocation
    outside the model (`is_drift_approval() == false`,
    `enforces_in_model_alignment() == false`).
  - `ai.toolcall` (catalog surface `ai.tools`, renamed to avoid colliding with
    repository `tools/`) validates JSON arguments and results against
    `codec.schema.Schema` and forbids generic shell string execution
    (`allows_raw_shell_strings() == false`).
  - `ai.runs` records steps in `storage.journal.Journal` and deduplicates side
    effects via `state.ReceiptLedger` so replay returns recorded results without
    re-executing effects (`promises_identical_model_regeneration() == false`,
    `replays_external_side_effects() == false`).
  - `ai.skills` catalogs declared capabilities, verifiable preconditions, and
    required authority without direct resource access
    (`has_direct_resource_access() == false`).
  - `ai.agents` composes `ai.generate`, `ai.guard`, `ai.toolcall`, `ai.runs`,
    `observe`, and `security.sandbox` in a bounded loop
    (`allows_direct_model_tool_execution() == false`).
  - `ai.multimodal` bounds compressed/decoded sizes and expansion ratios against
    decompression bombs while preserving frame timestamps and transform
    versions over `app.media` and `tensor`.
  - `ai.training` enforces leak-free dataset splits, SHA-256 checkpoints, and
    base-model-bound LoRA-style `AdapterWeights` behind `TrainerProviderRef`
    plus a deterministic pure-V reference linear adapter step via
    `linalg.autodiff`.
  - `ai.edge` evaluates privacy tiers and data classification strictly before
    cost, latency, or energy and supports explicit degraded offline fallbacks.
  - `ai.tiny` runs quantized `i8` ops inside a bounded `embedded.staticmem`
    static arena with explicit peak-RAM watermarks and zero implicit desktop
    tensor compatibility (`is_desktop_tensor_compatible() == false`).
  - `ai.embodied`, `ai.vla`, and `ai.world` operate strictly as offline
    evaluation and simulation adapters: proposals are untrusted descriptions
    with zero physical actuation authority, and world-model predictions carry
    explicit uncertainty bounds and are never treated as observed facts.
- **Dual memory mode (GC default & `-gc none`):** designed and gated for **0
  leaks** under Linux GCC ASan/LSan/UBSan (`make lsan` and `make ext-probe`)
  and **0 diagnostics** under `vlint` (`make lint`).
- **Strictly acyclic Phase-06 DAG:** runtime dependencies are restricted
  exclusively to the permitted Phase-06 lower-layer repositories pinned in
  [`.github/workflows/ci.yml`](.github/workflows/ci.yml) `v_deps`, audited by
  `python3 tools/check_imports.py`. Zero `vlib` name collisions (`kvcache`
  coexists cleanly with `vlib/cache`).

## Installation

Toolchain baselines are pinned in [`.v-version`](.v-version),
[`tools/v-commit`](tools/v-commit), [`vlint.toml`](vlint.toml),
[`tools/drift/cli-version`](tools/drift/cli-version), and
[`.github/workflows/ci.yml`](.github/workflows/ci.yml). Add `radoxv/ai` and
its direct dependencies to your `v.mod`:

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/ai',
		'https://github.com/radoxv/base',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/codec',
		'https://github.com/radoxv/collections',
		'https://github.com/radoxv/storage',
		'https://github.com/radoxv/state',
		'https://github.com/radoxv/inspect',
		'https://github.com/radoxv/observe',
		'https://github.com/radoxv/search',
		'https://github.com/radoxv/security',
		'https://github.com/radoxv/app',
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/compute',
		'https://github.com/radoxv/embedded',
		'https://github.com/radoxv/linalg',
	]
}
```

## Quick Start

Verify a model manifest against a strict license and SHA-256 policy, tokenize
UTF-8 text with explicit byte offsets, and export a `riskweir`-compatible
`neutral` JSONL trial under `-gc none`:

```v
module main

import ai
import ai.eval
import ai.models
import ai.tokenizer
import base.errors
import codec.json

fn run() ! {
	artifact := 'demo-weights-v1'.bytes()
	defer {
		unsafe { artifact.free() }
	}
	digest := ai.digest_bytes(artifact)
	tok_digest := ai.digest_str('demo-vocab-v1')

	manifest := models.Manifest{
		model_id:           'demo-linear'
		version:            '1.0.0'
		format_version:     1
		artifact_digest:    digest
		artifact_size_bytes: u64(artifact.len)
		tokenizer_id:       'demo-vocab'
		tokenizer_digest:   tok_digest
		quantization:       .fp64
		license:            models.ModelLicense{
			spdx_id:                'MIT'
			class:                  .permissive_oss
			origin_url:             'https://example.invalid/models/demo-linear'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		max_context_tokens: 128
	}
	allowed_lic := [models.LicenseClass.permissive_oss]
	defer {
		unsafe { allowed_lic.free() }
	}
	allowed_quant := [ai.QuantizationKind.fp64]
	defer {
		unsafe { allowed_quant.free() }
	}
	policy := models.ModelPolicy{
		allowed_licenses:      allowed_lic
		allowed_quantizations: allowed_quant
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    65536
		expected_tokenizer_id: 'demo-vocab'
	}
	mut reg := models.new_registry(models.RegistryConfig{
		max_models: 8
	})!
	defer {
		reg.destroy()
	}
	mut mref := reg.admit(manifest, artifact, policy)!
	defer {
		mref.destroy()
	}
	assert mref.is_valid()

	vocab := ['hello', ' ', 'world']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	specials := []tokenizer.SpecialTokenSpec{}
	mut tok := tokenizer.new_tokenizer(tokenizer.TokenizerConfig{
		vocab_version:          '1.0.0'
		corpus_id:              'demo'
		offset_unit:            .bytes
		unknown_policy:         .byte_fallback
		max_input_bytes:        1024
		max_output_tokens:      256
		allow_special_in_input: false
	}, vocab, specials)!
	defer {
		tok.destroy()
	}
	mut offsets := tok.encode_with_offsets('hello world')!
	defer {
		offsets.destroy()
	}
	assert offsets.len() == 3

	mut hex_buf := []u8{len: 71, cap: 71}
	defer {
		unsafe { hex_buf.free() }
	}
	n := ai.format_sha256_prefixed_into(digest, mut hex_buf)!
	digest_str := hex_buf[..n].bytestr()
	defer {
		unsafe { digest_str.free() }
	}
	jlimits := json.JsonLimits{
		max_bytes:        8192
		max_depth:        8
		max_tokens:       256
		max_string_bytes: 512
		max_members:      64
	}
	mut gen_cfg := eval.build_generation_config_json(.fp64, 0.0, 64, jlimits)!
	defer {
		unsafe { gen_cfg.free() }
	}
	lineage := eval.RiskweirLineage{
		model_id:               'demo-linear'
		model_digest:           digest_str
		prompt_id:              'prompt-v1'
		prompt_digest:          digest_str
		dataset_id:             'holdout-v1'
		dataset_digest:         digest_str
		split:                  'holdout'
		runner_id:              'ai-eval'
		runner_version:         ai.version
		scorer_id:              'exact-oracle'
		scorer_digest:          digest_str
		generation_config_json: gen_cfg
	}
	attest := eval.RiskweirAttestation{
		status:           .attested_iid
		attested_by:      'ci-harness'
		sampling_plan_id: 'plan-v1'
	}
	trials := [
		eval.RiskweirTrial{
			attempt_id:      'att-001'
			unit_id:         'unit-001'
			seed:            eval.int_seed(42)
			outcome:         .pass_zero
			recorded_at_utc: '2026-12-12T00:00:00Z'
		},
	]
	defer {
		unsafe { trials.free() }
	}
	mut jsonl := eval.export_riskweir_neutral_jsonl(trials, lineage, attest, jlimits)!
	defer {
		unsafe { jsonl.free() }
	}
	assert jsonl.len > 0
}

fn main() {
	run() or {
		errors.destroy_error(err)
		exit(1)
	}
}
```

From the library checkout, run the bundled example with `make test`.

## Modules

Every V6 catalog surface assigned to `radoxv/ai` maps to a dedicated, acyclic
module (error code range `150000..154999`):

| Module | Catalog surface | Error range | Specification |
| --- | --- | --- | --- |
| `ai` | Root shared AI vocabulary & taint lattice | `150000..150099` | [`docs/modules/ai.md`](docs/modules/ai.md) |
| `ai.models` | `ai.models` (P1) — local registry, manifest, SHA-256, license | `150100..150199` | [`docs/modules/models.md`](docs/modules/models.md) |
| `ai.tokenizer` | `ai.tokenizer` (P2) — vocab, offsets, streaming UTF-8 decoder | `150200..150299` | [`docs/modules/tokenizer.md`](docs/modules/tokenizer.md) |
| `ai.kvcache` | `ai.cache` (P2) — tenant-isolated paged KV cache & leases | `150300..150399` | [`docs/modules/kvcache.md`](docs/modules/kvcache.md) |
| `ai.guard` | `ai.guard` (P1) — data/control separation, permits, egress | `150400..150499` | [`docs/modules/guard.md`](docs/modules/guard.md) |
| `ai.multimodal` | `ai.multimodal` (P2) — bounded image/audio preprocessing | `150500..150599` | [`docs/modules/multimodal.md`](docs/modules/multimodal.md) |
| `ai.structured` | `ai.structured` (P1) — schema grammar & syntax/semantic report | `150600..150699` | [`docs/modules/structured.md`](docs/modules/structured.md) |
| `ai.inference` | `inference` (P1) — tensor sessions, binding & reference provider | `150700..150799` | [`docs/modules/inference.md`](docs/modules/inference.md) |
| `ai.generate` | `ai.generate` (P1) — streaming generation, sampler & stop reasons | `150800..150899` | [`docs/modules/generate.md`](docs/modules/generate.md) |
| `ai.retrieval` | `ai.retrieval` (P2) — pre-filter hybrid retrieval & citations | `150900..150999` | [`docs/modules/retrieval.md`](docs/modules/retrieval.md) |
| `ai.eval` | `ai.eval` (P1) — leakage checks, CI regression & Riskweir JSONL | `151000..151099` | [`docs/modules/eval.md`](docs/modules/eval.md) |
| `ai.toolcall` | `ai.tools` (P1) — schema-validated capability-gated tool calls | `151100..151199` | [`docs/modules/toolcall.md`](docs/modules/toolcall.md) |
| `ai.runs` | `ai.runs` (P1) — durable journaled runs & idempotent replay | `151200..151299` | [`docs/modules/runs.md`](docs/modules/runs.md) |
| `ai.training` | `ai.training` (P2) — split checks, checkpoints & adapter weights | `151300..151399` | [`docs/modules/training.md`](docs/modules/training.md) |
| `ai.embodied` | `ai.embodied` (P2) — physical observation context & proposals | `151400..151499` | [`docs/modules/embodied.md`](docs/modules/embodied.md) |
| `ai.serving` | `ai.serving` (P2) — continuous batching, admission & SLO metrics | `151500..151599` | [`docs/modules/serving.md`](docs/modules/serving.md) |
| `ai.skills` | `ai.skills` (P2) — declarative skill catalog & requirements | `151600..151699` | [`docs/modules/skills.md`](docs/modules/skills.md) |
| `ai.agents` | `agents` (P2) — bounded orchestration composing guard/tools/runs | `151700..151799` | [`docs/modules/agents.md`](docs/modules/agents.md) |
| `ai.edge` | `ai.edge` (P1) — privacy-first local/remote routing & fallback | `151800..151899` | [`docs/modules/edge.md`](docs/modules/edge.md) |
| `ai.tiny` | `ai.tiny` (P2) — static-arena quantized TinyML evaluation | `151900..151999` | [`docs/modules/tiny.md`](docs/modules/tiny.md) |
| `ai.vla` | `ai.vla` (P2) — offline Vision-Language-Action eval adapter | `152000..152099` | [`docs/modules/vla.md`](docs/modules/vla.md) |
| `ai.world` | `ai.world` (P2) — offline world-model simulation & uncertainty | `152100..152199` | [`docs/modules/world.md`](docs/modules/world.md) |

## Documentation

- [Architecture](docs/architecture.md) · [API Design](docs/api-design.md) · [Ownership & Lifetime](docs/ownership-lifetime.md)
- [Mathematical & Domain Laws](docs/laws.md) · [Behaviour Contracts](docs/contract.md) · [Testing Strategy](docs/testing.md)
- [DRIFT Governance](docs/governance.md) · [Evidence & Reproducibility](docs/evidence.md) · [Release Checklist](docs/release.md)

## Verification & Development

Native CI calls the shared `radoxv/.github` workflow pinned in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml). Run the full local
pre-flight check with the pinned toolchain:

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check
```

Individual targets: `make check-imports`, `make check-docs`, `make ext-probe`,
`make fmt`, `make vet`, `make test`, `make lsan`, `make lint`,
`make drift-check`, `make drift-gate`, and `make bridge-provenance`. On
GNU/Linux, `make package` creates a reproducible source tarball and
`SHA256SUMS` manifest under `.build/dist`. See the
[release checklist](docs/release.md).

### DRIFT Assurance

Native CI runs `drift check .drift` and verifies `PROVENANCE.sha256`. All
contracts in `.drift/contracts/` stay in draft until reviewed and sealed by the
repository owner with `drift approve`. See [governance](docs/governance.md) and
[evidence](docs/evidence.md).

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT License ([`LICENSE`](LICENSE)).
