# Agent Inference Examples

This directory contains the external API and verl-managed inference examples.

For the full setup guide, see the documentation:

[Run Agent Inference](https://uni-agent.readthedocs.io/en/latest/quickstart/agent-inference.html)

## Files

- `parallel_infer_api.py`: run tasks against an existing model API.
- `parallel_infer_verl.py`: let verl launch the rollout engine and use the training rollout path.
- `parallel_infer_verl_llmd.py`: same rollout path as `parallel_infer_verl.py`, with the
  `agent_loop_manager_class` exposed as a flag so you can A/B vanilla verl routing against
  [llm-d-router](https://github.com/llm-d-incubation/llm-d-rl) EPP routing.
- `parallel_verify_swe.py`: verify generated SWE patches.
- `task_config.yaml`: ReAct SWE-Bench task config.
- `task_config_claude_code.yaml`: Claude Code SWE-Bench task config.
- `runtime_env.yaml`: Ray runtime env example.

Minimal external API example:

```bash
BASE_URL=http://localhost:8000/v1 MODEL=<served-model-name> \
python examples/inference/parallel_infer_api.py \
    --data-path ~/data/swe_agent/swe_bench_verified.parquet \
    --task-config examples/inference/task_config.yaml \
    --limit 8
```

## llm-d-router vs. vanilla verl: SWE-Bench rollout A/B comparison

`parallel_infer_verl_llmd.py` drives the same ReAct/SWE-Bench rollout as `parallel_infer_verl.py`
(agentic, sandboxed, multi-step tool-calling — a much heavier request pattern than a single-turn
completion) through either vanilla verl's built-in `GlobalRequestLoadBalancer` or
[llm-d-router](https://github.com/llm-d-incubation/llm-d-rl)'s EPP endpoint picker, with
everything else (model, task config, dataset, GPU layout) held fixed. This isolates the router as
the only variable, so any difference in rollout wall-clock or per-request latency is attributable
to routing.

Routing only has something to route across when there is more than one vLLM replica: pick
`--tensor-parallel-size` below `--n-gpus-per-node` (e.g. `--tp 2 --n-gpus-per-node 8` gives 4
replicas). Running with `tensor_parallel_size` equal to the full GPU pool collapses both arms to
one replica and the comparison becomes meaningless.

Requires the [`llm_d_rl_verl_integration`](https://github.com/llm-d-incubation/llm-d-rl/tree/main/integrations/verl)
package installed for the llm-d arm (`uni_agent/framework/llmd_bridge.py` imports it lazily, so
`uni_agent` itself has no hard dependency on it), and an EPP config file (see the
[llm-d-rl KubeRay example](https://github.com/llm-d-incubation/llm-d-rl/tree/main/integrations/verl/deploy/kuberay)
for a starting point and its `epp-config.yaml`).

Baseline (vanilla verl routing):

```bash
python examples/inference/parallel_infer_verl_llmd.py \
    --data-path ~/data/swe_agent/swe_bench_verified.parquet \
    --model-path ~/models/Qwen3-Coder-30B-A3B-Instruct \
    --tool-parser qwen3_coder --n-gpus-per-node 8 --tensor-parallel-size 2 \
    --task-config examples/inference/task_config.yaml \
    --n 4 --limit 8 --result-path /tmp/baseline.json
```

llm-d-router (EPP routing):

```bash
python examples/inference/parallel_infer_verl_llmd.py \
    --data-path ~/data/swe_agent/swe_bench_verified.parquet \
    --model-path ~/models/Qwen3-Coder-30B-A3B-Instruct \
    --tool-parser qwen3_coder --n-gpus-per-node 8 --tensor-parallel-size 2 \
    --task-config examples/inference/task_config.yaml \
    --agent-loop-manager-class uni_agent.framework.llmd_bridge.LlmdRouterAgentFramework \
    --epp-config-file /etc/llmd-configs/epp-config.yaml \
    --epp-endpoints-file /tmp/epp-endpoints.yaml \
    --n 4 --limit 8 --result-path /tmp/llmd.json
```

What to compare:

- **Rollout wall-clock**: printed by both runs (`wall {wall:.1f}s`) and saved in `--result-path`.
- **EPP routing decisions**: `/tmp/epp.log` on the head node — confirms EPP is actually scoring
  and picking endpoints (per the llm-d-rl README's log-file reference), not silently no-op'ing.
- Increase `--limit`/`--n`/dataset size to generate enough concurrent sessions for the router to
  meaningfully load-balance across replicas — a handful of samples with low concurrency will not
  show a difference regardless of which router is used.

For a full step-by-step KubeRay reproduction (cluster setup on both head and worker pods,
exact run commands, and how to read every log artifact — including per-request EPP routing
proof via `VERL_REQLOG_DIR`), see
[LLMD_KUBERAY_SMOKE_TEST.md](LLMD_KUBERAY_SMOKE_TEST.md).
