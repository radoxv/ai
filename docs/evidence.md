# Evidence & Reproducibility — `radoxv/ai`

## 1. Local & CI Evidence Artifacts

- `tools/drift/run-drift.sh` creates an isolated `.drift-work/run.<ts>.<pid>`
  directory storing resolved contract views, bridge observation shards
  (`*.jsonl`), mutant plans, toolchain versions, commit SHA, and exit status.
- Never reuse stale shards across commits or fabricate observations.
- Verify vendored bridge integrity via `make bridge-provenance`
  (`sha256sum -c tools/drift/bridges/drift_v/PROVENANCE.sha256`).

## 2. Statistical Evaluation Evidence (`ai.eval` & Riskweir)

- Deterministic behavioural proof lives in DRIFT (`make drift-gate`).
- Stochastic LLM/AI promotion trials require sequential anytime-valid
  statistical evidence outside DRIFT. `ai.eval` exports pure-V `neutral` JSONL
  trial streams (`attempt_id`, `unit_id`, `seed`, `outcome`, `lineage`,
  `protocol_attestation`, `recorded_at`, `source_adapter: "neutral"`) directly
  ingestible by `plumbline/riskweir` (`ingest --adapter neutral`) without
  introducing any runtime dependency on `plumbline`.
- Single-sample outputs or unredacted traces are never admissible as release
  evidence.

## 3. Release Claim Verification

- Before release closeout, verify completion claims against current HEAD Git,
  CI, DRIFT, and GitHub Release SLSA attestation receipts using
  [Assertide](https://github.com/rad-ox/assertide) (`release-closeout.py`).
  Assertide outputs carry `action_authority: "none"` and never authorize
  publication by themselves.
