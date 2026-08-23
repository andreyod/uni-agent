# llm-d-router vs. vanilla verl on KubeRay: reproducible smoke test

Validated end-to-end on a KubeRay cluster with 1 head pod + 1 worker pod (8× H200 GPUs),
deployed from [llm-d-rl's KubeRay example](https://github.com/llm-d-incubation/llm-d-rl/tree/main/integrations/verl/deploy/kuberay)
(`verl-cluster`, namespace `andreyo-rl`). This doc captures exactly what was run, in order,
so it can be repeated or adapted.

## 0. Prerequisites

- A KubeRay cluster already deployed via the llm-d-rl manifest (`deploy/kuberay/deploy.sh apply`).
  This gives you: `verl` pre-cloned at `/tmp/verl/verl` on both pods, `llm_d_rl_verl_integration`
  pip-installed, EPP/Envoy binaries fetched to `/opt/llm-d-bins`, `/etc/llmd-configs/epp-config.yaml`
  mounted from the `llmd-epp-configs` ConfigMap, and Docker available via a `dind` sidecar.
- A local checkout of `uni-agent` with the llm-d bridge
  ([uni_agent/framework/llmd_bridge.py](../../uni_agent/framework/llmd_bridge.py)) and the A/B
  driver script ([parallel_infer_verl_llmd.py](parallel_infer_verl_llmd.py)).
- `kubectl` access to the cluster (`KUBECONFIG` pointed at it, correct namespace).

Identify your pods once and reuse the names below:

```bash
export KUBECONFIG=/path/to/your.kubeconfig
export NAMESPACE=andreyo-rl
HEAD=$(kubectl get pod -n "$NAMESPACE" -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')
WORKER=$(kubectl get pod -n "$NAMESPACE" -l ray.io/node-type=worker -o jsonpath='{.items[0].metadata.name}')
echo "HEAD=$HEAD WORKER=$WORKER"
```

## 1. Cluster setup (one-time, both pods)

### 1.1 Confirm the cluster is idle and check what's already installed

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- ray status
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- python3 -c "import uni_agent" # expect: ModuleNotFoundError
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c 'cd /tmp/verl/verl && git rev-parse HEAD'
```

### 1.2 Align verl on both pods to uni_agent's tested commit

The llm-d-rl manifest pins an older `verl` commit than `uni_agent` needs (confirmed missing
`verl.utils.tokenizer.chat_template`, which `uni_agent`'s gateway imports). Upgrade **both**
pods to the same commit `uni_agent`'s own `verl` submodule is pinned to:

```bash
UNI_AGENT_VERL_COMMIT=78bba31d1a6b95084d83f8bddd59c190ca704144   # git -C verl rev-parse HEAD in your uni-agent checkout

for POD in "$HEAD" "$WORKER"; do
  CONTAINER=$([ "$POD" = "$HEAD" ] && echo ray-head || echo ray-worker)
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- bash -c "
    cd /tmp/verl/verl
    git fetch origin $UNI_AGENT_VERL_COMMIT
    git checkout $UNI_AGENT_VERL_COMMIT
    git rev-parse HEAD
  "
done
```

### 1.3 Copy `uni_agent` (with the llm-d bridge) onto both pods

From your local `uni-agent` checkout:

```bash
cd /path/to/uni-agent
mkdir -p /tmp/uni_agent_pkg/examples/inference
rsync -a --exclude='.git' --exclude='verl' --exclude='.venv' uni_agent/ /tmp/uni_agent_pkg/uni_agent/
cp pyproject.toml /tmp/uni_agent_pkg/
cp examples/inference/parallel_infer_verl.py examples/inference/parallel_infer_verl_llmd.py \
   /tmp/uni_agent_pkg/examples/inference/

for POD in "$HEAD" "$WORKER"; do
  CONTAINER=$([ "$POD" = "$HEAD" ] && echo ray-head || echo ray-worker)
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- mkdir -p /tmp/uni_agent_src/examples/inference
  kubectl cp /tmp/uni_agent_pkg/. "$NAMESPACE/$POD:/tmp/uni_agent_src" -c "$CONTAINER"
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- bash -c "cd /tmp/uni_agent_src && pip install --no-deps -e ."
done
```

To iterate on the bridge later, only re-`kubectl cp` + reinstall the changed files — no need to
repeat the `verl` checkout.

### 1.4 Install the missing Python deps (both pods)

```bash
for POD in "$HEAD" "$WORKER"; do
  CONTAINER=$([ "$POD" = "$HEAD" ] && echo ray-head || echo ray-worker)
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- pip install "swebench==4.1.0" "TransferQueue==0.1.8"
done
```

**Pin `swebench` — do not install it unpinned.** `uni_agent/tasks/swe_bench/reward.py` and
`uni_agent/tasks/swe_rebench/reward.py` both import `swebench.harness.test_spec.python`, a
module `swebench` removed in its `5.0.0` restructuring (confirmed: `swebench==5.0.1` has no
`harness/test_spec` package at all, only `harness/log_parsers`). An unpinned `pip install
swebench` silently grabs whatever is latest at install time and breaks reward scoring with
`ModuleNotFoundError: No module named 'swebench.harness.test_spec'` — every rollout session
still completes (the agent runs fine), but scoring fails for all of them, which then surfaces
as a confusing downstream `AssertionError: number of items:[0] < k_partitions:[N]` rather than
the real import error. `4.1.0` is the last version confirmed to still have this module.

The llm-d-rl manifest's baked-in `llm_d_rl_verl_integration` install can lag its own `llm_d_rl_common`
dependency (import fails with `ModuleNotFoundError: llm_d_rl_common` when the bridge tries to use it).
If §1.5's import check below fails on that module, install it the same way `uni_agent` itself is
installed — rsync the source from the llm-d-rl checkout and `pip install --no-deps -e .` on both pods:

```bash
LLM_D_RL_SRC=/path/to/llm-d-rl   # your local checkout of github.com/llm-d-incubation/llm-d-rl
for POD in "$HEAD" "$WORKER"; do
  CONTAINER=$([ "$POD" = "$HEAD" ] && echo ray-head || echo ray-worker)
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- mkdir -p /tmp/llm_d_rl_common_src
  kubectl cp "$LLM_D_RL_SRC/common/." "$NAMESPACE/$POD:/tmp/llm_d_rl_common_src" -c "$CONTAINER"
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- bash -c "cd /tmp/llm_d_rl_common_src && pip install --no-deps -e ."
done
```

Adjust the source subpath (`common/`) to wherever `llm_d_rl_common`'s `pyproject.toml`/`setup.py`
actually lives in your checkout — this only needs doing once per cluster.

### 1.5 Verify imports on both pods

```bash
for POD in "$HEAD" "$WORKER"; do
  CONTAINER=$([ "$POD" = "$HEAD" ] && echo ray-head || echo ray-worker)
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- python3 -c "
import uni_agent.framework.llmd_bridge
import llm_d_rl_verl_integration.llmd_epp.agent_loop_manager
import transfer_queue
print('imports OK')
"
done
```

### 1.6 Preprocess a small SWE-Bench Verified slice (head pod only)

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cd /tmp/uni_agent_src
python3 -m uni_agent.tasks.swe_bench.preprocess \
    --local-save-dir /tmp/verl/data/uni_agent --max-instances 2
'
```

Writes `/tmp/verl/data/uni_agent/swe_bench_verified.parquet`. Raise `--max-instances` for a
larger run (each instance pulls its own multi-GB Docker image on first use — see 1.7).

### 1.7 Write the ReAct/SWE-Bench task config (head pod only)

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cat > /tmp/verl/data/uni_agent/task_config.yaml <<EOF
- name: swe_bench
  sandbox:
    provider: docker
    runtime_timeout: 1800
  agent:
    name: react
    max_steps: 40
    tools:
      - name: stateful_shell
        command_timeout: 120
        env_vars:
          PAGER: "cat"
          GIT_PAGER: "cat"
          MANPAGER: "cat"
          TQDM_DISABLE: "1"
          PIP_PROGRESS_BAR: "off"
      - name: str_replace_editor
      - name: submit
    model:
      temperature: 0.8
      top_p: 0.9
      max_total_tokens: 16384
EOF
'
```

`provider: docker` uses the dind sidecar directly — no sandbox-provider credentials needed.
`max_total_tokens: 16384` is a small budget for a fast smoke test; use a much larger value
(e.g. 65536+) for a run intended to actually resolve real issues.

### 1.8 Pre-pull the SWE-Bench instance image(s) (head pod, optional but recommended)

Pulling happens automatically on first sandbox start, but pre-pulling avoids surprises mid-run:

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- python3 -c "
import pandas as pd
df = pd.read_parquet('/tmp/verl/data/uni_agent/swe_bench_verified.parquet')
for _, row in df.iterrows():
    print(row['extra_info']['tools_kwargs']['task']['sandbox']['image'])
"
# then, for each image printed:
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- docker pull <image>
```

### 1.9 Know your cluster has two independent Docker daemons

**Both the head pod and the worker pod run their own separate `dind` sidecar** — two entirely
independent Docker daemons with independently cached images, not one shared daemon. `Sandbox`
tasks can be scheduled by Ray onto *either* node (check the driver log for the `ip=` tag on the
`_run_agent_runner_ray_task` line that fails, or run `docker events` on each pod's daemon during a
run to see which one actually receives the container-create events), so any fix that touches a
cached SWE-Bench image — e.g. baking in a missing package — must be applied **identically on both
pods' daemons**, not just the one you happened to test on first. A symptom that "the fix works,
but the exact same failure recurs on retry" is the signature of this: the retry landed on the
other node's daemon, which still has the old, unfixed image.

If a sandboxed run fails with a missing binary/package inside the SWE-Bench container (e.g. tmux
not installed, tripping [`ShellTool`'s tmux fallback installer](../../uni_agent/tools/shell.py) —
which itself can fail if the image's apt mirrors are unreachable, see below), fix the cached image
on **both** pods:

```bash
# This cluster's egress blocks archive.ubuntu.com/security.ubuntu.com; azure.archive.ubuntu.com
# works as a substitute mirror. Adjust the package list / mirror swap to whatever's missing.
cat > /tmp/image-fix.Dockerfile <<'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
RUN sed -i 's/archive\.ubuntu\.com/azure.archive.ubuntu.com/g; s/security\.ubuntu\.com/azure.archive.ubuntu.com/g' /etc/apt/sources.list \
 && apt-get update && apt-get install -y tmux
EOF

for POD in "$HEAD" "$WORKER"; do
  CONTAINER=$([ "$POD" = "$HEAD" ] && echo ray-head || echo ray-worker)
  kubectl cp /tmp/image-fix.Dockerfile "$NAMESPACE/$POD:/tmp/image-fix.Dockerfile" -c "$CONTAINER"
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- bash -c \
    'docker build --build-arg BASE_IMAGE=<image>:latest -t <image>:latest -f /tmp/image-fix.Dockerfile /tmp'
done
```

Rebuilding and retagging with the *same* image name/tag means `DockerSandbox`'s default
`pull_policy: "missing"` picks up the fixed image on the next sandbox start with no code changes —
but only on the daemon(s) where you actually ran the rebuild.

## 2. Running the A/B comparison

Both arms use the same driver, [`parallel_infer_verl_llmd.py`](parallel_infer_verl_llmd.py); only
the `--agent-loop-manager-class` (and EPP flags) differ. Pick a model already cached on the pod
(`ls /tmp/verl/models`) and a tool parser matching its chat template — `hermes` for a plain Qwen3
model, `qwen3_coder` for Qwen3-Coder.

`--tensor-parallel-size` must be **less than** `--n-gpus-per-node` or there is only one vLLM
replica and the two arms become equivalent by construction. `tp=2` against 8 GPUs gives 4
replicas.

### 2.1 Baseline: vanilla verl routing

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cd /tmp/uni_agent_src
nohup env PYTHONPATH="/tmp/uni_agent_src:/tmp/verl/verl" python3 -m examples.inference.parallel_infer_verl_llmd \
    --data-path /tmp/verl/data/uni_agent/swe_bench_verified.parquet \
    --model-path /tmp/verl/models/Qwen3-4B \
    --tool-parser hermes \
    --n-gpus-per-node 8 --tensor-parallel-size 2 \
    --task-config /tmp/verl/data/uni_agent/task_config.yaml \
    --n 1 --limit 2 --result-path /tmp/baseline_result.json \
    --log-dir /tmp/uni_agent_logs_baseline \
    > /tmp/baseline_run.log 2>&1 &
disown
'
```

### 2.2 llm-d-router arm

Same command, plus `--agent-loop-manager-class` and the EPP config path (the ConfigMap-mounted
file from the llm-d-rl deployment):

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cd /tmp/uni_agent_src
nohup env PYTHONPATH="/tmp/uni_agent_src:/tmp/verl/verl" python3 -m examples.inference.parallel_infer_verl_llmd \
    --data-path /tmp/verl/data/uni_agent/swe_bench_verified.parquet \
    --model-path /tmp/verl/models/Qwen3-4B \
    --tool-parser hermes \
    --n-gpus-per-node 8 --tensor-parallel-size 2 \
    --task-config /tmp/verl/data/uni_agent/task_config.yaml \
    --agent-loop-manager-class uni_agent.framework.llmd_bridge.LlmdRouterAgentFramework \
    --epp-config-file /etc/llmd-configs/epp-config.yaml \
    --epp-endpoints-file /tmp/epp-endpoints.yaml \
    --n 1 --limit 2 --result-path /tmp/llmd_result.json \
    --log-dir /tmp/uni_agent_logs_llmd \
    > /tmp/llmd_run.log 2>&1 &
disown
'
```

Wait for the run to finish (watch for the `inference summary` block), then jump to §3 for the
per-request routing evidence.

### 2.3 Scaling up

- `--limit N`: number of distinct SWE-Bench problems.
- `--n N`: independent rollout sessions (attempts) per problem — the group size a GRPO/GSPO-style
  method would sample. Higher `--n` means more concurrent sessions contending for the same vLLM
  replicas, which is the condition where router quality actually matters; `--n 1` mostly tests
  correctness, not routing.
- Re-run §1.6 with a larger `--max-instances` and pre-pull the additional images (§1.8) before
  raising `--limit`.

This driver only exercises the rollout path (`generate_sequences_and_wait`) — no actor worker
group, no optimizer, no advantage/loss computation. It is not running GRPO or any RL method; it
isolates rollout/routing performance from training. To compare under real training, wire the same
`--agent-loop-manager-class` values into a `verl.trainer.main_ppo` recipe instead (e.g. adapt
[`examples/quickstart/training/train_qwen3_moe.sh`](../quickstart/training/train_qwen3_moe.sh)) —
done in
[`examples/quickstart/training/LLMD_GRPO_AB_TRAINING.md`](../quickstart/training/LLMD_GRPO_AB_TRAINING.md),
which runs a real GRPO A/B comparison (vanilla verl vs. llm-d-router) on SWE-reBench, sized for
this same cluster's single 8-GPU worker node.

## 3. Result logs

Each run produces four kinds of artifacts. Paths below match §2's `--result-path`/`--log-dir`
flags — adjust if you changed them.

### 3.1 Driver stdout/stderr (`/tmp/baseline_run.log`, `/tmp/llmd_run.log`)

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- tail -100 /tmp/llmd_run.log
```

Contains Ray/vLLM engine startup, per-engine throughput lines, and the final block:

```
--------------- inference summary ----------------
  mean rm_score        0.0000   (over 2 sessions)
  mean over prompts    0.0000   (over 2 prompts)
  scored sessions       2 / 2    (2 prompts x n=1)
  failed prompts        0
------------------- wall 124.9s -------------------
```

`EngineCore died unexpectedly` / `KeyError: '/psm_...'` tracebacks **after** this summary block are
benign shared-memory teardown noise from process shutdown, not run failures — confirmed by
checking the driver process exit and the result JSON (§3.2) on multiple runs.

### 3.2 Result JSON (`--result-path`)

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- cat /tmp/llmd_result.json
```

```json
{
  "model_path": "/tmp/verl/models/Qwen3-4B",
  "served_model_name": "Qwen3-4B",
  "num_prompts": 2,
  "num_scored_sessions": 2,
  "mean_rm_score": 0.0,
  "scores": [0.0, 0.0],
  "scores_by_uid": { "...": [0.0], "...": [0.0] }
}
```

`mean_rm_score`/`scores` are SWE-Bench pass/fail (1.0 = resolved). Compare this file between the
two arms for reward parity — it should match closely, since routing shouldn't change *what* the
model outputs, only *how fast*/*which replica* served it.

### 3.3 Per-session agent logs and trajectories (`--log-dir`)

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- ls /tmp/uni_agent_logs_llmd/
# session-sample-0-rollout-0-<uuid>/
# session-sample-1-rollout-0-<uuid>/
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- ls /tmp/uni_agent_logs_llmd/session-sample-0-rollout-0-*/
```

One directory per rollout session, containing that session's full agent transcript/trajectory —
this is where to look for *what the agent actually did* (tool calls, sandbox output, final patch),
independent of which router served it.

### 3.4 Per-request routing evidence (llm-d arm only): `VERL_REQLOG_DIR`

This is the definitive proof that requests were actually routed through EPP, not just that EPP
started. **Ray actors do not inherit your shell's environment variables** — `env VAR=... python3
...` on the driver command does *not* reach the Ray actors that run `EPPLLMClient.generate()`.
You must inject it via `ray.init(runtime_env=...)`. Use this wrapper instead of calling the module
directly for this one thing:

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cat > /tmp/run_with_reqlog.py <<PYEOF
import sys
import ray

_orig_init = ray.init
def _patched_init(*args, **kwargs):
    kwargs.setdefault("runtime_env", {})
    kwargs["runtime_env"].setdefault("env_vars", {})
    kwargs["runtime_env"]["env_vars"]["VERL_REQLOG_DIR"] = "/tmp/reqlog"
    return _orig_init(*args, **kwargs)
ray.init = _patched_init

sys.argv[0] = "parallel_infer_verl_llmd"
from examples.inference.parallel_infer_verl_llmd import main
main()
PYEOF
'
```

Then run the llm-d arm through this wrapper instead of `python3 -m examples.inference.parallel_infer_verl_llmd`:

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
rm -rf /tmp/reqlog
cd /tmp/uni_agent_src
nohup env PYTHONPATH="/tmp/uni_agent_src:/tmp/verl/verl" python3 /tmp/run_with_reqlog.py \
    --data-path /tmp/verl/data/uni_agent/swe_bench_verified.parquet \
    --model-path /tmp/verl/models/Qwen3-4B \
    --tool-parser hermes \
    --n-gpus-per-node 8 --tensor-parallel-size 2 \
    --task-config /tmp/verl/data/uni_agent/task_config.yaml \
    --agent-loop-manager-class uni_agent.framework.llmd_bridge.LlmdRouterAgentFramework \
    --epp-config-file /etc/llmd-configs/epp-config.yaml \
    --epp-endpoints-file /tmp/epp-endpoints.yaml \
    --n 1 --limit 2 --result-path /tmp/llmd_result.json \
    --log-dir /tmp/uni_agent_logs_llmd \
    > /tmp/llmd_run.log 2>&1 &
disown
'
```

After it completes:

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
ls -la /tmp/reqlog/
cat /tmp/reqlog/*.jsonl
'
```

One `reqlog-<pid>.jsonl` per `_GatewayActor` process, one line per generation request:

```json
{"ts": 1785748070.86, "request_id": "session-sample-0-rollout-0-...", "turn": 0, "endpoint": "10.0.9.181:38685", "prompt_hash": "0652ed1b...", "prompt_tokens": 2157, "output_tokens": 702, "pick_s": 1.00489, "gen_s": 2.40042}
```

What to check:
- **`pick_s` present and non-trivial (~1s in this config)** on every line confirms EPP's gRPC
  `pick()` was actually called per request — not bypassed.
- **`endpoint` varies across lines** for the same `request_id` confirms EPP is distributing one
  session's turns across multiple replicas (vs. pinning to one) — cross-reference against
  `/tmp/epp-endpoints.yaml` (§3.5) for the full replica set.
- A `reqlog-<pid>.jsonl` with 0 lines is not an error — a `_GatewayActor` that wasn't dispatched
  any sessions in that run simply never calls `generate()`.

There is no vanilla-verl equivalent of this file — `GlobalRequestLoadBalancer` doesn't write a
reqlog. To compare routing behavior against baseline, use §3.1's per-engine throughput lines and
overall wall-clock instead.

### 3.5 EPP's own artifacts (llm-d arm only)

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- cat /tmp/epp-endpoints.yaml   # replica discovery, written by the bridge
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- cat /tmp/epp.log             # EPP process log
```

`/tmp/epp.log` at default verbosity (`v=1`) only logs startup/config, not per-request scoring
decisions — use §3.4's reqlog for per-request evidence instead. Raise `VERL_EPP_VERBOSITY` (per
the llm-d-rl KubeRay README) if you need EPP's own decision log.

## 4. Cleanup between runs

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
docker ps -a -q | xargs -r docker rm -f   # stray sandbox containers, if a run was interrupted
rm -f /tmp/epp-endpoints.yaml /tmp/epp.log
rm -rf /tmp/reqlog
'
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- ray status   # confirm 0/8 GPU usage before the next run
```

`DockerSandbox` tears down its container at the end of each session automatically; the cleanup
above is only needed after an interrupted/crashed run.
