# Module Specification — `ai.edge`

- **Catalog surface:** `ai.edge` (P1)
- **Layer:** 3 (`edge/`)
- **Error range:** `151800..151899`
- **Runtime imports:** `ai`, `ai.inference`, `ai.models`, `base.errors`, `base.resources`, `compute`, `math`, `tensor`

## Responsibilities

Privacy-first routing across local CPU/NPU/GPU devices and optional remote
services balancing privacy tier, quality floor, latency, energy, memory, and
cost with explicit offline fallback.

## Public API

- `PrivacyTier` (`.unset`, `.local_only_strict`, `.on_prem_private`, `.remote_allowed`)
- `TargetKind` (`.unset`, `.local_cpu`, `.local_npu`, `.local_gpu`, `.remote_on_prem`, `.remote_public_cloud`)
- `OptimizeGoal` (`.unset`, `.min_latency`, `.min_energy`, `.min_cost`, `.balanced`)
- `QualityFloor` (`validate() !`), `DeviceProfile` (`validate() !`), `LocalModel` (`validate() !`), `RoutePolicy` (`validate() !`)
- `RouteDecision` (`is_valid`)
- `RouterConfig` (`validate() !`), `EdgeRouter` (`new_router`, `add_device`, `register_local_model`, `route(provenance ai.ProvenanceTag, required_memory_bytes u64, policy RoutePolicy) !RouteDecision`, `len`, `destroy`)

## Invariants & Ownership

- **Privacy strictly precedes cost/latency/quality:** `.remote_service` targets are rejected unconditionally whenever `policy.privacy == .local_only_strict`, `policy.offline_mode == true`, or `ai.data_class_exceeds(data_class, policy.max_data_class_remote)`.
- Degraded local offline fallback activates only when `quality.allow_degraded_offline_fallback == true` and `measured_accuracy >= quality.degraded_min_accuracy`.
- Rejects non-finite latency/energy/accuracy/cost metrics fail-closed.
