# Release Checklist — `radoxv/ai`

1. **Version & metadata parity:** confirm `v.mod`, `ai.v` (`pub const version`),
   `CHANGELOG.md` (`## X.Y.Z`, no date in heading), `.v-version`,
   `tools/v-commit`, `vlint.toml`, and `.github/workflows/{ci,release}.yml`
   (matching immutable 40-char workflow SHA) agree cleanly (`make check-docs`).
2. **Owner DRIFT approval:** confirm `.drift/config.toml` and all 22
   `.drift/contracts/ai-*.toml` contracts are owner-approved via `drift approve`
   and pass `make drift-check`, `make drift-gate`, and `drift sweep`.
3. **Full pre-flight & CI green:** confirm `V_C_ERROR_BUG_REPORT_DISABLED=1 make check`
   passes locally (0 LSan leaks, 0 `vlint` diagnostics, `ext-probe` green,
   Windows cross-check clean) and GitHub Actions CI (`ci / ci-gate`) is green
   on both Linux and Windows.
4. **Repository hardening:** apply branch/tag rulesets, topics, and discussions
   via `tools/harden-github-repo.sh --repo radoxv/ai --ci-check "ci / ci-gate"`.
5. **Reproducible source packaging:** run `make package` and verify both inner
   and outer `SHA256SUMS` manifests under `.build/dist/`.
6. **Tagged GitHub Release & SLSA attestation:** push the owner-authorized
   annotated tag `vX.Y.Z` so `.github/workflows/release.yml` publishes the
   verified GitHub Release assets and SLSA provenance attestation.
7. **Assertide closeout:** run the Assertide `release-closeout.py` verification
   against the published tag, CI, DRIFT, and `gh-attestation` receipts.
