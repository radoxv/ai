# Changelog

All notable changes to `radoxv/ai` are documented in this file.
Release timestamps live in Git tags and GitHub Releases.

## [Unreleased]

## 0.1.0

- Implement 22 acyclic AI modules covering all 21 Phase-06 V6 catalog surfaces
  (`ai`, `ai.models`, `ai.tokenizer`, `ai.kvcache`, `ai.guard`, `ai.multimodal`,
  `ai.structured`, `ai.inference`, `ai.generate`, `ai.retrieval`, `ai.eval`,
  `ai.toolcall`, `ai.runs`, `ai.training`, `ai.embodied`, `ai.serving`,
  `ai.skills`, `ai.agents`, `ai.edge`, `ai.tiny`, `ai.vla`, `ai.world`) with
  disjoint error codes in `150000..154999`.
- Rename catalog surfaces `ai.cache` → `ai.kvcache` (avoids `vlib/cache`
  shadowing) and `ai.tools` → `ai.toolcall` (avoids repository `tools/`
  collision).
- Dogfood lower-layer `radoxv/*` types directly across the Phase-06 DAG without
  duplicating error, context, budget, JSON/schema/text, search, security,
  journal, receipt, media, tensor, compute, static-memory, or autodiff
  primitives.
- Add pure-V `plumbline/riskweir` `neutral` JSONL trial export in `ai.eval`
  (binary outcome, explicit seed, 12-key lineage with canonical `generation_config`,
  protocol attestation, and `RiskweirPolicyMeta` validation) with zero runtime
  dependency on `plumbline`.
- Verify 0 ASan/LSan/UBSan leaks under `-gc none`, 0 `vlint` diagnostics,
  external `VMODULES` probe (`make ext-probe`), Windows cross-check, and 22
  DRIFT behavioural contracts (`ai-api@1`).
