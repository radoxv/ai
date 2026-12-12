# DRIFT Tooling (`radoxv/ai`)

This directory holds the vendored `drift_v` bridge (verified by
`bridges/drift_v/PROVENANCE.sha256`), pinned CLI metadata (`cli-version`,
`revision`), test bindings (`tests/`), and local/PR runner scripts
(`run-drift.sh`, `run-pr-tests.sh`).

- All `.drift/contracts/*.toml` contracts use the `ai-api@1` profile.
- Every contract stays in draft until explicitly reviewed and sealed by the
  repository owner with `drift approve`.
- Never fabricate observations, hand-edit `[approval]`, or import `drift_v` in
  production code.
