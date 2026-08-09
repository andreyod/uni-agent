# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

Uni-Agent is a framework for training long-horizon RL agents. It lets you plug in any agent harness
(white-box, framework-native loops or black-box CLIs like Claude Code / mini-swe-agent), run thousands of
sessions concurrently against isolated sandboxes, and collect token-level trajectories as training-ready
data (SFT and RL) for the `verl` trainer. It is used both for standalone agent inference/evaluation
(e.g. SWE-Bench) and for full async RL training.

## Commands

```bash
# Install (editable, non-training workflows)
python -m pip install -e .

# Install verl for RL training (bundled as a git submodule)
git submodule update --init --recursive
pip install --no-deps -e ./verl

# Optional task/sandbox deps installed on demand, e.g.:
pip install swebench                              # SWE-Bench task
pip install modal                                  # Modal sandbox backend
pip install volcengine-python-sdk swe-rex          # veFaaS sandbox backend
# Docker sandbox just needs a running Docker daemon (`docker version`)

# Dev hooks
python -m pip install pre-commit
pre-commit install

# Lint/format/typecheck + compile check (run before opening a PR)
pre-commit run --all-files --show-diff-on-failure

# Run a single test file (smallest relevant selection locally; CI runs broader checks)
python -m pytest tests/uni_agent/framework/test_task_runner.py

# Run a single test
python -m pytest tests/uni_agent/framework/test_task_runner.py::test_reward_info_forwards_agent_completion
```

Notes on tests:
- Files/tests suffixed `_on_cpu` are safe to run without GPU/accelerator hardware.
- Many tests import `verl` and `torch` directly (e.g. `tests/uni_agent/support.py` pulls in
  `verl.workers.rollout.replica`), so the `verl` submodule must be initialized and installed even for
  non-training test runs.
- `tests/special_sanity/` validates PR metadata (see PR title rules below) and is run by CI, not day-to-day dev.

## Architecture

Uni-Agent decomposes an agent workload into small, independently replaceable layers. Each layer has a
single owner — when adding behavior, put it in the layer that owns it rather than reaching across:

- **Task** (`uni_agent/tasks/`) — owns the episode lifecycle, sample metadata, config, reward, and
  verification. `Task(ABC)` builds its own `Sandbox` and `Agent` from a `TaskConfig`, then computes reward.
  Concrete tasks: `SWEBenchTask`, `SWEREBenchTask`.
- **Agent** (`uni_agent/agents/`) — owns the solving strategy: either runs its own loop (white-box) or
  launches an external harness (black-box). `Agent(ABC).run(sandbox, messages) -> AgentResult`.
  Concrete agents: `ReActAgent` (framework-native tool-calling loop against an OpenAI-compatible
  endpoint), `ClaudeCodeAgent` (launches the Claude Code CLI/SDK), `MiniSweAgent` (wraps mini-swe-agent).
- **Tool / Toolbox** (`uni_agent/tools/`) — a `Tool` owns one model-visible action; a `Toolbox` binds a
  set of `Tool` instances to one `Sandbox`. Concrete tools: `ShellTool` (`stateful_shell`),
  `str_replace_editor` (`edit_file.py`), `finish`, `submit`.
- **Sandbox** (`uni_agent/sandbox/`) — owns the execution environment, lifecycle, filesystem, and command
  data plane. `Sandbox(ABC)` exposes `exec`/`exec_shell`/`read_file`/`write_file`/`upload`/`download` as an
  async context manager with retry/timeout. `SandboxBackend` (Protocol) is the narrow surface `Tool`
  depends on, decoupled from full sandbox lifecycle ownership. Backends: `LocalSandbox`, `DockerSandbox`,
  and remote providers `modal`, `vefaas`, `openyuanrong`.
- **Gateway** (`uni_agent/gateway/`) — owns model-protocol adaptation, session routing, and token-level
  trajectory capture for training. `GatewayActor` (a Ray actor wrapping a FastAPI app) exposes
  `/sessions/{id}/v1/chat/completions` and `/v1/messages`; `GatewaySession` tracks the token-level
  conversation chain (with rollback/branching) and materializes `Trajectory` objects. `adapters/openai.py`
  and `adapters/anthropic.py` translate wire formats to/from the internal representation. `GatewayManager`
  is the driver-side pool that load-balances session creation across `GatewayActor`s.
- **Framework** (`uni_agent/framework/`) — owns rollout orchestration, failure isolation, and
  training-record delivery. `framework/entry.py` is the integration point with `verl`:
  `AgentFrameworkRolloutAdapter` is wired in via `actor_rollout_ref.rollout.agent.agent_loop_manager_class`,
  builds a `GatewayManager` and an `AgentFrameworkWorker` (Ray actor wrapping
  `OpenAICompatibleAgentFramework`). `task_runner.run_task` is the default per-sample `AgentRunner` that
  resolves a `Task` from config and drives it to completion.
- **Logging** (`uni_agent/logging/`) — owns shared context, handlers, artifacts, and sensitive-data
  redaction. `LogContext`/`sample_logging` thread a per-session log id through the Framework → Ray task →
  Gateway boundary so all layers write to the same per-session log file.

### Runtime flow (training path)

`generate_sequences(prompts)` fans out per sample: Framework asks `GatewayManager` for a session
(`SessionHandle` with a `base_url`) → dispatches `task_runner.run_task` → `Task` builds its `Sandbox` and
`Agent` → `Agent` (e.g. `ReActAgent`) drives an OpenAI-compatible loop against the session's `base_url`,
which lands on the Gateway's `/sessions/{id}/v1/chat/completions` → adapter normalizes the request →
`GatewaySession.run_generation()` calls the injected inference backend and accumulates token-level
trajectory data → after the agent finishes, the Task computes reward and returns a `TaskResult` →
Framework finalizes the session to get `Trajectory` objects and writes them into verl's TransferQueue.

Everything async-first: `Agent.run`, `Sandbox.start/stop/_exec`, `Tool.run`, `Toolbox.call`,
`GatewaySession.run_generation`, `AgentFramework.generate_sequences` are all `async def`. Failures are
isolated per-sample/session (`asyncio.gather(..., return_exceptions=True)`) so one bad sandbox/session
never aborts the whole batch.

### Registry pattern

Agent/Sandbox/Task/Tool all use the same shape: a module-level `{name: class}` registry dict, a
`register_x(name)` class decorator, a lazy `{name: module_fqn}` map so optional/heavy deps (e.g. `modal`,
Claude Code SDK) are only imported when that specific backend is actually used, and a `build_x(config)` /
`get_x(name)` factory. When adding a new Agent/Sandbox/Task/Tool, follow this exact pattern rather than
importing the concrete class directly elsewhere.

### Configuration

- **Pydantic models** (`extra="forbid"`) define the public config surface: `AgentConfig`/`ModelConfig`,
  `TaskConfig`, `SandboxConfig`, tool `args_model`/`config_model`. Polymorphic fields (e.g.
  `TaskConfig.agent`) use `SerializeAsAny` + a `field_validator` that dispatches through the relevant
  registry by a `name` key.
- **Plain dataclasses** hold internal/runtime state: `AgentResult`, `TaskResult`, `ExecResult`,
  `GatewayActorConfig`, `Trajectory`.
- **`TaskConfigResolver`** (`uni_agent/tasks/config.py`) composes two user-facing layers plus runtime
  state, in this order: a per-task-name **Task Config** YAML (run-level defaults — agent, tools, sandbox
  provider, sampling), a per-sample **Sample Config** dict (merged recursively on top; lists/scalars
  replace rather than merge), and finally the live model endpoint/API key/model name, which are injected
  as runtime state and cannot be overridden by Sample Config.
- The `verl` trainer config (OmegaConf/Hydra-style, under `actor_rollout_ref.rollout.custom.agent_framework.*`)
  lives one layer above `uni_agent` and is read via `OmegaConf.select` in `framework/entry.py` /
  `framework/framework.py`; `uni_agent` itself has no direct Hydra dependency.
- Example task configs: `examples/quickstart/inference/task_config_react.yaml`,
  `examples/quickstart/inference/task_config_claude_code.yaml`.

## Coding conventions

- Ruff (line length 120) + `ruff-format` + mypy + `compileall` run via pre-commit; `verl/` and
  `uni_agent/tools/` are excluded from ruff/compileall (mypy still runs over `uni_agent/tools/`).
- Keep new behavior in the layer that owns it (see Architecture above) rather than adding cross-layer
  shortcuts — e.g. reward policy belongs in a Task, provider failures belong in a Sandbox, protocol
  encoding belongs in the Gateway.
- PR titles are enforced by CI and must be `[area] type: summary`, lowercase, e.g.
  `[agents, sandbox] feat: add isolated harness execution`. Areas: `agents, framework, gateway, logging,
  sandbox, tasks, tools, training, app, docs, examples, ci, build, deps, misc`. Types: `feat, fix, refactor,
  perf, test, docs, chore, revert`. Prefix `[BREAKING]` for changes to public API, Task/Sample Config,
  dataset, model protocol, trajectory contract, checkpoint, or documented workflow. Stacked series use
  `[1/N]`.
- Add regression tests for fixes and boundary tests for public contracts; cover lifecycle cleanup and
  failure paths for async/remote resources (sandboxes, gateway sessions).
- Update docs/examples when APIs, configuration, or workflows change; include reproducible measurements
  for any scheduling/throughput/memory/training-performance claims.

## Approaching common tasks

**Adding a new Task** (e.g. a new benchmark): create `uni_agent/tasks/<name>/task.py` with a
`TaskConfig` subclass and a `Task` subclass implementing `run()`; add a `reward.py` computing
`compute_reward`; register via `@register_task("<name>")` and add it to the lazy module map in
`uni_agent/tasks/registry.py`. Look at `uni_agent/tasks/swe_bench/` as the reference implementation.

**Adding a new Sandbox backend**: subclass `Sandbox` in `uni_agent/sandbox/<provider>.py`, implement
`_exec` plus lifecycle, register via `@register_sandbox("<provider>")`, add to the lazy module map in
`uni_agent/sandbox/registry.py`. `LocalSandbox` is the simplest reference; `DockerSandbox` shows a
container-backed one.

**Adding a new Tool**: subclass `Tool` in `uni_agent/tools/<name>.py`, define `args_model`/`config_model`,
implement async `run()`, register via `@register_tool("<name>")`. Tools depend only on `SandboxBackend`
(the narrow Protocol), not the full `Sandbox` ABC — don't add a dependency on sandbox lifecycle methods.

**Adding a new Agent**: white-box agents subclass `Agent` and drive their own loop (see `ReActAgent` for
the tool-calling pattern against an OpenAI-compatible model client); black-box agents launch an external
harness process/SDK and adapt its output into `AgentResult` (see `ClaudeCodeAgent`, `MiniSweAgent`).
Register via `@register_agent("<name>")` in `uni_agent/agents/registry.py`.

**Debugging a failing episode/session**: trajectories, rewards, and logs are all keyed by the same
per-session log id (`LogContext`/`sample_logging`), so start from the per-session log file rather than
grepping global logs. For protocol-level issues (malformed tool calls, wrong message shape), check
`uni_agent/gateway/adapters/` (`openai.py`/`anthropic.py`) and `gateway/session/codec.py`
(`MessageCodec`) first — most "the model did something weird" bugs are actually adapter/codec
translation bugs, not agent bugs. For sandbox-side failures, `Sandbox.__aenter__` retries with backoff and
`Toolbox.__aenter__` rolls back partially-started tools — check whether a failure is being swallowed by
that retry/rollback logic before assuming the underlying command is broken.

**Docs**: conceptual documentation lives in `docs/source/concepts/` (one file per abstraction:
`agent.md`, `task-and-reward.md`, `sandbox.md`, `tool-and-toolbox.md`, `gateway-and-trajectories.md`) and
should be updated alongside any change to a public interface described there.
