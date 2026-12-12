# Agent guide

`radoxv/ai` — Phase-06 V AI library (compiler pin: `.v-version` and
`tools/v-commit`). Support default GC and `-gc none` with 0 ASan/LSan/UBSan
leaks and 0 `vlint` diagnostics. Use no external dependencies beyond the
Phase-06 lower layers declared in `v.mod` and `.github/workflows/ci.yml`.

## Read only what the change needs

1. Start with the target module (`ai.v` or one of the 21 submodules) and nearby
   tests. When DRIFT is active, use `drift recall query` to locate the relevant
   seam. Do not bulk-read `docs/` or all contracts.
2. Public API → `docs/api-design.md` and `docs/modules/<mod>.md`.
3. Manual memory (`-gc none`) or concurrency → `docs/ownership-lifetime.md`.
4. Covered behaviour → only the affected `.drift/contracts/ai-<mod>.toml` and
   the DRIFT skill.
5. V compiler or `vlib` bugs → follow the
   [upstream V guide](https://github.com/radoxv/.github/blob/main/docs/upstream-v.md).

## Hard invariants

- Keep imports acyclic and strictly within `tools/check_imports.py` (never
  import `drift_v`, `vlib/log`, `plumbline`, or lateral/upper repos); run
  `make check-imports`.
- Fail closed on `.unset` enums, invalid zero values, non-finite floats, and
  out-of-bounds inputs; never partially mutate state on rejection.
- Keep authority strictly separated from AI: untrusted inputs, retrieved
  chunks, model outputs, and tool responses never grant authority, never bypass
  `ai.guard` / `security.capabilities` / `security.sandbox`, never execute raw
  shell strings, and never trigger physical actuation.
- Enforce privacy constraints strictly before cost/latency in `ai.edge`, and
  pre-retrieval access filters before ranking/output in `ai.retrieval`.
- Use `import base.context as bctx` for ecosystem contexts. Keep unsafe code
  confined, avoid `os.stat`, `os.mmap_open`, and `vlib/log`, and make every
  owning type's `destroy()` idempotent under `-gc none`. Set
  `V_C_ERROR_BUG_REPORT_DISABLED=1` for all V checks.
- Never weaken checks or oracles. Preserve negative cases and failing seeds;
  report missing or blocked evidence. Never fabricate observations or reuse
  stale evidence.
- Never run `drift approve` on the owner's behalf. Do not edit trust roots or
  workflows without explicit owner approval.
- Update `CHANGELOG.md` under `## [Unreleased]` or use the `skip-changelog`
  label. On green code PRs, consider a
  [Countergreen](https://github.com/rad-ox/countergreen) test-adequacy review
  before merge and an [Assertide](https://github.com/rad-ox/assertide)
  evidence-bound check on completion/release handoffs.

## Verify

- `make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`,
  `make vet`, `make test`, `make lsan`, `make lint`, `make drift-check`,
  `make drift-gate`, `make bridge-provenance`; `make check` runs all together.
- Start with checks closest to the change; report exactly what passed, failed,
  or was not run.
