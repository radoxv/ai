# Architecture — `radoxv/ai`

`radoxv/ai` is the Phase-06 AI library of the `radoxv` V6 ecosystem. It covers
all 21 catalog surfaces assigned to `radoxv/ai` via 22 focused, strictly
acyclic modules (root vocabulary `ai` + 21 submodules).

## 1. Module Naming & Collision Hygiene

Two catalog names are adjusted at the V filesystem boundary so no standard
library or repository directory is shadowed:

| Catalog surface | V submodule | Reason |
| --- | --- | --- |
| `ai.cache` | `ai.kvcache` (`kvcache/`) | Avoids shadowing `vlib/cache` (`build-submodule-vlib-conflict`) |
| `ai.tools` | `ai.toolcall` (`toolcall/`) | Avoids colliding with repository build tooling directory `tools/` |

Every other surface maps 1:1 to a submodule (`models`, `tokenizer`, `guard`,
`multimodal`, `structured`, `inference`, `generate`, `retrieval`, `eval`,
`runs`, `training`, `embodied`, `serving`, `skills`, `agents`, `edge`, `tiny`,
`vla`, `world`).

## 2. Four-Layer Acyclic Internal DAG

All internal imports point strictly downward (verified by
`python3 tools/check_imports.py`):

- **Layer 0 (Root Vocabulary):** `ai`
- **Layer 1 (Core Primitives & Isolation Boundaries):**
  `ai.models`, `ai.tokenizer`, `ai.kvcache`, `ai.guard`, `ai.multimodal`,
  `ai.structured`, `ai.retrieval`, `ai.eval`, `ai.runs`
- **Layer 2 (Execution, Adaptation & Safety Composition):**
  `ai.inference` (`models`), `ai.generate` (`models`, `tokenizer`),
  `ai.toolcall` (`guard`), `ai.training` (`models`), `ai.embodied` (`guard`),
  `ai.serving` (`kvcache`), `ai.tiny` (`models`)
- **Layer 3 (Orchestration, Routing & Offline Evaluation Adapters):**
  `ai.skills` (`guard`, `toolcall`), `ai.agents` (`guard`, `runs`,
  `toolcall`), `ai.edge` (`inference`, `models`), `ai.vla` (`embodied`,
  `models`, `multimodal`), `ai.world` (`embodied`, `models`)

## 3. External Phase-06 Runtime Dependencies (Progressive Dogfooding)

Allowed external runtime dependencies are restricted strictly to the pinned
Phase-06 lower layers in `.github/workflows/ci.yml`:

- `base` (`errors`, `context as bctx`, `clock`, `resources`, `validate`)
- `memory` (`memory`, `memory.pool`)
- `kernels` (`kernels`, `kernels.random`, `kernels.stats`)
- `codec` (`codec`, `codec.json`, `codec.schema`, `codec.text`)
- `collections` (`collections.bitset`, `collections.slots`)
- `storage` (`storage.journal`, `storage.pages`)
- `state` (`state.ReceiptLedger`, `state.ReceiptStatus`)
- `inspect` (`inspect.Digest`)
- `observe` (`observe.ClockRef`, `observe.TraceContext`)
- `search` (`search`, `search.analyzer`, `search.fulltext`, `search.vector`)
- `security` (`security`, `security.capabilities`, `security.primitives`, `security.sandbox`)
- `app` (`app.media`)
- `tensor` (`tensor`, `tensor.quantized`)
- `compute` (`compute`)
- `embedded` (`embedded.staticmem`)
- `linalg` (`linalg`, `linalg.autodiff`)

Transitive and test-only dependencies (`tasks`, `flow`, `bench`, `check`) are
pinned in `ci.yml` `v_deps` for clean external builds and property/law tests. Production code never imports `drift_v`,
`vlib/log`, `plumbline`, or any lateral/upper repository.

## 4. Disjoint Error Code Allocation (`150000..154999`)

Each module owns a dedicated 100-code block constructed via
`base.errors.new_literal`:

- `150000..150099`: `ai`
- `150100..150199`: `ai.models`
- `150200..150299`: `ai.tokenizer`
- `150300..150399`: `ai.kvcache`
- `150400..150499`: `ai.guard`
- `150500..150599`: `ai.multimodal`
- `150600..150699`: `ai.structured`
- `150700..150799`: `ai.inference`
- `150800..150899`: `ai.generate`
- `150900..150999`: `ai.retrieval`
- `151000..151099`: `ai.eval`
- `151100..151199`: `ai.toolcall`
- `151200..151299`: `ai.runs`
- `151300..151399`: `ai.training`
- `151400..151499`: `ai.embodied`
- `151500..151599`: `ai.serving`
- `151600..151699`: `ai.skills`
- `151700..151799`: `ai.agents`
- `151800..151899`: `ai.edge`
- `151900..151999`: `ai.tiny`
- `152000..152099`: `ai.vla`
- `152100..152199`: `ai.world`
- `152200..154999`: reserved

## 5. Security, Authority, and Epistemic Boundaries

1. **Out-of-model enforcement:** All capability checks, approval validation,
   egress filtering, and budget enforcement live outside the model in
   `ai.guard`, `ai.toolcall`, and `security`.
2. **Data/control separation:** User prompts, retrieved documents, tool
   responses, model outputs, physical sensors, and synthetic trajectories are
   tagged untrusted and cannot upgrade to authority.
3. **No physical actuation:** `ai.embodied`, `ai.vla`, and `ai.world` emit
   untrusted proposals or uncertain predictions for offline review and
   simulation—never actuator commands.
4. **No bundled opaque C runtimes:** External model runners (ONNX Runtime,
   llama.cpp, remote HTTP endpoints, hardware NPUs) plug in through explicit
   `*ProviderRef` vtables; pure-V deterministic reference providers allow
   complete local verification without FFI.
5. **DRIFT vs operational approvals:** Operational `guard.ApprovalToken`s and
   `Receipt`s govern runtime actions only; they are never DRIFT behavioral
   approvals or release gates.
