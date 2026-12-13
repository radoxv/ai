# ai

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/ai/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/ai/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

AI runtime, guardrail, evaluation, and agent orchestration library for V:
verified local model registries, Unicode tokenization, local tensor inference,
streaming generation, schema-constrained output, paged KV cache, serving,
access-filtered retrieval, typed tool calling, replayable runs, edge/TinyML,
and offline embodied/VLA/world evaluation adapters.

- **Data separated from authority:** model outputs, retrieved chunks, tool responses, and sensor inputs stay tainted data and cannot bypass `ai.guard`, `security.capabilities`, execute raw shell strings, or trigger physical actuation.
- **Provider boundaries:** inference and training run behind `InferenceProviderRef`/`TrainerProviderRef` with pure-V reference implementations (no bundled ONNX or `llama.cpp` C runtime).
- **GC and `-gc none`:** owning registries, caches, tokenizers, and streams clean up via `destroy()`; Linux CI checks 0 leaks under ASan/LSan/UBSan.

## Installation

Install into `VMODULES` (`v install https://github.com/radoxv/ai`), or declare
direct dependencies in `v.mod` (exact tested refs including transitive deps
live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

<details>
<summary><code>v.mod</code> dependencies (17 entries)</summary>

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

</details>

For verified multi-module installation from pinned release tarballs, see the
[organization distribution guide](https://github.com/radoxv/.github/blob/main/README.md#ecosystem-bill-of-materials-bom-and-clean-room-smoke-test)
([`ecosystem/versions.json`](https://github.com/radoxv/.github/blob/main/ecosystem/versions.json)
and [`tools/bootstrap_vmodules.py`](https://github.com/radoxv/.github/blob/main/tools/bootstrap_vmodules.py)).

## Quick Start

Verify a model manifest against a SHA-256 and license policy, admit it to a
local registry, and tokenize UTF-8 text with explicit byte offsets:

```v
module main

import ai
import ai.models
import ai.tokenizer
import base.errors

fn run() ! {
	artifact := 'demo-weights-v1'.bytes()
	manifest := models.Manifest{
		model_id:            'demo-linear'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     ai.digest_bytes(artifact)
		artifact_size_bytes: u64(artifact.len)
		tokenizer_id:        'demo-vocab'
		tokenizer_digest:    ai.digest_str('demo-vocab-v1')
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'MIT'
			class:                  .permissive_oss
			origin_url:             'https://example.invalid/models/demo-linear'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		max_context_tokens:  128
	}
	policy := models.ModelPolicy{
		allowed_licenses:      [models.LicenseClass.permissive_oss]
		allowed_quantizations: [ai.QuantizationKind.fp64]
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    65536
		expected_tokenizer_id: 'demo-vocab'
	}

	mut reg := models.new_registry(models.RegistryConfig{ max_models: 8 })!
	defer {
		reg.destroy()
	}
	mut mref := reg.admit(manifest, artifact, policy)!
	defer {
		mref.destroy()
	}
	assert mref.is_valid()

	mut tok := tokenizer.new_tokenizer(tokenizer.TokenizerConfig{
		vocab_version: '1.0.0', corpus_id: 'demo', offset_unit: .bytes
		unknown_policy: .byte_fallback, max_input_bytes: 1024, max_output_tokens: 256
	}, ['hello', ' ', 'world'], []tokenizer.SpecialTokenSpec{})!
	defer {
		tok.destroy()
	}
	mut offsets := tok.encode_with_offsets('hello world')!
	defer {
		offsets.destroy()
	}
	assert offsets.len() == 3
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('ai quick start failed')
		exit(1)
	}
}
```

See [`examples/basic/main.v`](examples/basic/main.v) for Riskweir-compatible
`neutral` JSONL evaluation export and `-gc none` leak-free teardown (verified
with `make lsan`).

## Modules

`ai.kvcache` avoids colliding with `vlib/cache`, and `ai.toolcall` avoids
colliding with the repository `tools/` directory.

<details open>
<summary><strong>Core, Models, Tokenization, Inference &amp; Serving</strong> (8 modules)</summary>

| Module | Import | Summary |
| :--- | :--- | :--- |
| [AI](docs/modules/ai.md) | `import ai` | Shared taint/provenance lattice, SHA-256 digests, token-usage accounting |
| [Models](docs/modules/models.md) | `import ai.models` | Local model registry with SHA-256, license, quantization, and tokenizer checks |
| [Tokenizer](docs/modules/tokenizer.md) | `import ai.tokenizer` | Collision-free special tokens, byte/codepoint offsets, streaming UTF-8 `StreamDecoder` |
| [KVCache](docs/modules/kvcache.md) | `import ai.kvcache` | Tenant- and digest-isolated paged KV cache with generational `CacheLease` |
| [Inference](docs/modules/inference.md) | `import ai.inference` | Tensor-in/tensor-out sessions behind `InferenceProviderRef` + reference provider |
| [Generate](docs/modules/generate.md) | `import ai.generate` | Pull-based `TokenStream`, backpressure, cancellation, sampling, `StopReason` |
| [Structured](docs/modules/structured.md) | `import ai.structured` | Bounded grammar compiler over `codec.schema.Schema` separating syntax from semantics |
| [Serving](docs/modules/serving.md) | `import ai.serving` | Bounded admission, continuous batching, KV lease cleanup, TTFT/TPOT quantiles |

</details>

<details>
<summary><strong>Retrieval, Guardrails, Tools, Runs, Skills &amp; Agents</strong> (7 modules)</summary>

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Retrieval](docs/modules/retrieval.md) | `import ai.retrieval` | Pre-filter `collections.bitset.Bitmap` access checks and untrusted `Citation` tagging |
| [Eval](docs/modules/eval.md) | `import ai.eval` | Split-leakage checks, confidence intervals, redacted traces, `neutral` JSONL export |
| [Guard](docs/modules/guard.md) | `import ai.guard` | Out-of-model data/control separation, egress allowlists, parameter-bound permits |
| [Toolcall](docs/modules/toolcall.md) | `import ai.toolcall` | Schema-validated, capability-gated typed tool execution (no raw shell strings) |
| [Runs](docs/modules/runs.md) | `import ai.runs` | `storage.journal` step logs and `state.ReceiptLedger` side-effect replay deduplication |
| [Skills](docs/modules/skills.md) | `import ai.skills` | Declarative skill catalog with preconditions and required capabilities |
| [Agents](docs/modules/agents.md) | `import ai.agents` | Bounded agent loop composing `generate`, `guard`, `toolcall`, `runs`, and `sandbox` |

</details>

<details>
<summary><strong>Multimodal, Training, Edge/Tiny &amp; Offline Embodied</strong> (7 modules)</summary>

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Multimodal](docs/modules/multimodal.md) | `import ai.multimodal` | Decompression-bomb-bounded image/audio preprocessing over `app.media` and `tensor` |
| [Training](docs/modules/training.md) | `import ai.training` | Leak-free dataset splits, SHA-256 checkpoints, LoRA-style `AdapterWeights`, reference step |
| [Edge](docs/modules/edge.md) | `import ai.edge` | Privacy-first local/remote routing with explicit offline fallbacks |
| [Tiny](docs/modules/tiny.md) | `import ai.tiny` | Static-arena quantized `i8` ops over `embedded.staticmem` with peak-RAM watermarks |
| [Embodied](docs/modules/embodied.md) | `import ai.embodied` | Offline physical observation context and untrusted action proposals |
| [VLA](docs/modules/vla.md) | `import ai.vla` | Offline Vision-Language-Action evaluation adapter |
| [World](docs/modules/world.md) | `import ai.world` | Offline world-model predictions carrying explicit uncertainty bounds |

</details>

## Scope & Limits

- **No cross-hardware determinism:** seeded sampling reproduces runs only on matching hardware and providers, never across different GPUs/CPUs or backends.
- **Syntax is not truth:** schema-constrained output (`ai.structured`) enforces grammar validity, not factual or semantic correctness.
- **Replay skips external effects:** `ai.runs` returns recorded receipts on replay instead of re-executing side effects or guaranteeing identical model regeneration.
- **Offline embodied adapters only:** `ai.embodied`, `ai.vla`, and `ai.world` have zero physical actuation authority; world-model rollouts are predictions, never observed facts.

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md) · [Ownership & Lifetime (`-gc none`)](docs/ownership-lifetime.md)
- [Mathematical Laws](docs/laws.md) · [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md)
- [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md) · [Changelog](CHANGELOG.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`tools/drift/cli-version`](tools/drift/cli-version),
and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (22 contracts / 158
cases, all owner-approved; any new contract changes stay in draft until sealed
with `drift approve`).

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check   # full local verification gate
make package                                  # reproducible source archive and SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

`make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`, `make lsan`, `make lint`, `make drift-check`, `make drift-gate`, and `make bridge-provenance`.

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests, Linux ASan/LSan/UBSan checks, `vlint`, and
DRIFT schema validation (`drift check`). The mutation-backed DRIFT gate runs
locally and on protected releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
