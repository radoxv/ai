# Behaviour Contracts & DRIFT Assurance — `radoxv/ai`

[DRIFT](https://github.com/rad-ox/drift) schema `0.3` is the sole authoritative
behavioural contract for `radoxv/ai`. Documentation explains, and never
overrides, approved `.drift/contracts/ai-*.toml` contracts.

## 1. Profile & Contract Layout

- All 22 modules have dedicated contracts in `.drift/contracts/ai-<mod>.toml`
  using the `.drift/profiles/ai-api@1.toml` profile.
- Every contract declares explicit `scope.indirect = "none"`, explicit
  `bind.code` / `scope.code` entries verified via `drift sweep`, `writes = []`
  on error-atomicity cases. Prefer small review cards; the `ai.eval` contract
  spans dataset validation, regression evaluation, export, and text metrics.
- Bridge tests live in `tools/drift/tests/` and import production modules with
  qualified `import ai.<submod>` paths; production code never imports `drift_v`.

## 2. Separation of Operational Authority from DRIFT Approval

Operational security objects in `ai.guard`, `ai.toolcall`, `ai.runs`, and
`ai.agents` (`Permit`, `ApprovalToken`, `Receipt`) govern **runtime execution
only**. They are strictly distinct from:

- **DRIFT behavioural approvals** (`[approval]` seals created by the repository
  owner via `drift approve`), and
- **Release-qualification evidence** (verified via protected CI gates and
  [Assertide](https://github.com/rad-ox/assertide)).

No agent or script may run `drift approve` or hand-edit `[approval]`, proof
`*.jsonl`, or `*.meta.json` artifacts.
