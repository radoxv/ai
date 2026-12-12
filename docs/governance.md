# Governance — `radoxv/ai`

- **Owner-controlled DRIFT approvals:** `.drift/config.toml` and all
  `.drift/contracts/ai-*.toml` contracts require explicit repository-owner
  review and sealing via `drift approve`. Agents and automated tooling never
  self-approve contracts or edit trust roots.
- **Pinned toolchain & workflows:** `.v-version`, `tools/v-commit`,
  `tools/drift/cli-version`, `tools/drift/revision`,
  `tools/drift/bridges/drift_v/PROVENANCE.sha256`, and immutable 40-character
  commit SHAs in `.github/workflows/{ci,release}.yml` must only be updated with
  explicit owner consent.
- **Repository hardening:** Branch protection, required status check
  (`ci / ci-gate`), signed tag rulesets, secret scanning, and push protection
  are managed via `tools/harden-github-repo.sh`.
- **Security disclosures:** Report vulnerabilities privately according to
  [`.github/SECURITY.md`](../.github/SECURITY.md).
