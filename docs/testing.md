# Verification & Testing Strategy — `radoxv/ai`

`radoxv/ai` validates every change through layered, deterministic gates with
zero fabricated or stale evidence.

## 1. Mandatory Local Pre-Flight (`make check`)

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check
```

This runs, in order:

1. `make check-imports`: verifies the 4-layer acyclic internal DAG and strict
   Phase-06 external import allowlist (`tools/check_imports.py`).
2. `make check-docs`: verifies version parity, DRIFT contract/case counts,
   per-module doc coverage, internal Markdown link integrity, and compiles the
   `README.md` Quick Start snippet under `-W -gc none -check`.
3. `make ext-probe`: compiles an external `VMODULES` consumer importing
   `vlib/cache` alongside `ai` and all 21 submodules (proving zero shadowing
   and `-skip-unused` C compilation of transitive generics including
   `storage.journal`) and runs `examples/basic/main.v` under both default GC
   and `-gc none` + ASan/LSan/UBSan.
4. `make fmt` and `make vet`: checks formatting and runs `v vet` on all `.v`
   files including `*_test.v`.
5. `make test`: executes all native unit, negative, boundary, and law test
   suites and public examples.
6. `make lsan`: compiles and executes every `*_test.v` binary and example
   under `-gc none` with Linux GCC ASan/LSan/UBSan (`exitcode=23` on any leak).
7. `make lint`: verifies `vlint.toml` and runs `vlint --fail-on-warn
   --check-suppressions .` (0 diagnostics).
8. `make drift-check`, `make drift-gate`, `make bridge-provenance`: verifies
   vendored bridge hashes, checks all `.drift/contracts/*.toml`, runs bound
   bridge tests under `-gc none`, and evaluates contract mutants.

Additionally run Windows cross-check before push:

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 v -os windows -check ai.v
```

## 2. Test Coverage Layers

- **Unit & negative tests:** cover every fail-closed `.unset` enum, zero-value
  `Config`/`Policy`, invalid digest/UTF-8/JSON, NaN/Inf, overflow, expired or
  revoked permit/approval, cross-tenant leakage, and error atomicity.
- **Property & law tests:** pinned `check.Seed` sequences against independent
  reference oracles (see [Mathematical & Domain Laws](laws.md)).
- **Riskweir interoperability tests (`ai.eval`):** verify exported `neutral`
  JSONL conforms strictly to `riskweir.run/1` neutral ingestion schema using
  `codec.json.parse` in pure V without adding any `plumbline` runtime
  dependency.
- **Opt-in Countergreen review:** `make countergreen` supports external
  read-only `COUNTERGREEN_DIR` and `COUNTERGREEN_CONFIG` replay to surface
  missing assertions; it is opt-in and never a blocking push gate.

## 3. Claim Boundaries

- Passing tests establish scoped evidence on pinned inputs and toolchains; they
  do not prove cross-hardware floating-point determinism, in-model LLM
  alignment, OS-level hardware isolation outside `security.sandbox`, or
  safety-critical physical certification.
