# Module Specification — `ai.serving`

- **Catalog surface:** `ai.serving` (P2)
- **Layer:** 2 (`serving/`)
- **Error range:** `151500..151599`
- **Runtime imports:** `ai`, `ai.kvcache`, `base.context as bctx`, `base.errors`, `compute`, `kernels`, `kernels.stats`, `math`, `observe`

## Responsibilities

Bounded request admission, continuous-batching prefill/decode scheduling with
tenant fairness, KV cache lease lifecycle coordination, and SLO latency/goodput
reporting (`TTFT`, `TPOT`, `p50`/`p99`, `J/token`) via
`kernels.stats.QuantileSketch`.

## Public API

- `OverloadPolicy` (`.unset`, `.reject_immediately`, `.shed_lowest_priority`)
- `FairnessPolicy` (`.unset`, `.fifo`, `.round_robin_tenant`, `.priority_weighted`)
- `BatchStepKind` (`.unset`, `.prefill`, `.decode`, `.mixed_continuous`)
- `SloConfig` (`validate() !`), `AdmissionPolicy` (`validate() !`), `ServingRequest` (`validate() !`)
- `PlannedBatch` (`len`, `request_id_at`, `destroy`), `LatencyReport`
- `ServingScheduler` (`new_scheduler(policy, quantile_cfg, mut kv)`, `admit`, `next_batch`, `record_prefill_done`, `record_decode_token`, `complete_request`, `cancel_request`, `metrics`, `queued_len`, `active_len`, `destroy`)

## Invariants & Ownership

- Rejects requests exceeding `max_prompt_tokens`, expired deadlines, or full queues (when `.reject_immediately`) without mutating queue or KV cache state.
- `ServingScheduler` binds to a single `KvCache`; every admitted request acquires a `kvcache.CacheLease` that is unconditionally released upon `complete_request`, `cancel_request`, deadline expiration in `next_batch`, or `destroy()`.
- `next_batch` enforces `max_batch_tokens` and selected `FairnessPolicy`.
- `ServingScheduler` and `PlannedBatch` expose idempotent `destroy()`.
