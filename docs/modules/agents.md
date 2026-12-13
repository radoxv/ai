# Module Specification — `ai.agents`

- **Catalog surface:** `agents` (P2)
- **Layer:** 3 (`agents/`)
- **Error range:** `151700..151799`
- **Runtime imports:** `ai`, `ai.guard`, `ai.runs`, `ai.toolcall`, `base.context as bctx`, `base.errors`, `base.resources`, `observe`, `security`, `security.capabilities`, `security.sandbox`

## Responsibilities

Bounded agent orchestration composing `ai.guard`, `ai.toolcall`,
`ai.runs`, `observe`, and `security.sandbox`—without redefining tool schemas,
authorization, or journaling.

## Public API

- Honest boundary predicates: `allows_direct_model_tool_execution() == false`, `has_ambient_authority() == false`
- `AgentStopReason`, `StepActionKind`
- `ModelProposal` (`new_model_proposal`, `validate() !`, `destroy`), `PlanStepFn`, `PlannerRef` (`validate() !`)
- `SandboxRunner` (`no_sandbox`, `new_enforced_sandbox_runner`, `is_valid`, `destroy`)
- `AgentConfig` (`validate() !`), `AgentRequest` (`validate() !`)
- `AgentOutcome` (`destroy`; carries optional `pending_approval`)
- `Agent` (`new_agent`, `run(mut ctx bctx.Context, req AgentRequest, mut g guard.Guard, mut cap_reg capabilities.CapabilityRegistry, mut reg toolcall.ToolRegistry, mut session runs.RunSession, mut sbox SandboxRunner) !AgentOutcome`, `destroy`)

## Invariants & Ownership

- Models never invoke tools directly: every `.request_tool` proposal is treated as untrusted input, checked against `runs.RunSession.lookup_recorded` (so replays never repeat side effects), validated and authorized via `toolcall.ToolRegistry.call` + `guard.Guard`, and recorded durably.
- `.request_sandbox_exec` fails closed when `sbox` is absent or denies isolation; never falls back to unsandboxed execution. Only `sandbox.ExitOutcome.exited_ok` finalizes a sandbox step as `.succeeded`; every non-ok outcome (`.exited_error`, `.killed_timeout`, `.killed_oom`, `.killed_fuel`, `.canceled`, `.provider_fault`, `.unset`) finalizes `.failed` with empty payload, records a failed guard receipt, and returns a structured error (replays of `.failed` sandbox steps also fail closed).
- Loop strictly enforces `max_steps`, `max_tool_calls`, `token_budget`, and `bctx.Context` cancellation/deadline.
