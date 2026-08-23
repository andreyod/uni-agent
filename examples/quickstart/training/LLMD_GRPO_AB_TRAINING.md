# GRPO A/B training: llm-d-router vs. vanilla verl on KubeRay

Follows on from [`examples/inference/LLMD_KUBERAY_SMOKE_TEST.md`](../../inference/LLMD_KUBERAY_SMOKE_TEST.md),
which validated the llm-d bridge (`uni_agent/framework/llmd_bridge.py`) at eval/rollout scale
only (`generate_sequences_and_wait`, no actor update, no optimizer step). This doc runs **real
GRPO RL training** — `verl.trainer.main_ppo` with `algorithm.adv_estimator=grpo` — A/B'd
between vanilla verl routing and llm-d-router (EPP) routing, on SWE-reBench.

GRPO is not a separate trainer: it's the same `verl.trainer.main_ppo` entrypoint used for PPO,
selected purely via `algorithm.adv_estimator=grpo`. The llm-d bridge class
(`LlmdRouterAgentFramework`) satisfies the exact same `agent_loop_manager_class` contract
that both training and eval-only rollout consume identically — so the llm-d arm of a training
run differs from the vanilla arm by exactly one class swap plus two EPP config paths.

Validated on the same KubeRay cluster as the eval smoke test: 1 head pod + 1 worker pod
(8x H200 GPUs), namespace `andreyo-rl`. Unlike the eval smoke test, this recipe uses the
**FSDP** backend (`--config-name=ppo_trainer`, verl's default) rather than Megatron — this
cluster's worker group is structurally capped at one 8-GPU node, so none of the existing
multi-node Megatron training scripts in this directory (`train_qwen3_moe.sh`,
`train_qwen3p5_dense.sh`, `train_npu_qwen3_moe.sh`) fit; every batch-size/response-length/
concurrency number here is sized for one node, not copied from those scripts.

## 0. Prerequisites

- Complete `examples/inference/LLMD_KUBERAY_SMOKE_TEST.md` §0-1 first (cluster access,
  `uni_agent`+verl commit alignment, `llm_d_rl_verl_integration`/`llm_d_rl_common` deps, EPP
  config) — this doc assumes that one-time setup already works. If the cluster was
  recreated/rescaled since, redo it before continuing here.
- The cluster's `fsdp-workers` RayCluster worker group scaled to at least 1 replica (it may
  be scaled to 0 between sessions to save GPU cost):

  ```bash
  export KUBECONFIG=/path/to/your.kubeconfig
  export NAMESPACE=andreyo-rl
  kubectl -n "$NAMESPACE" patch raycluster verl-cluster --type='json' \
    -p='[{"op":"replace","path":"/spec/workerGroupSpecs/0/replicas","value":1},
         {"op":"replace","path":"/spec/workerGroupSpecs/0/minReplicas","value":1},
         {"op":"replace","path":"/spec/workerGroupSpecs/0/maxReplicas","value":1}]'
  kubectl get pods -n "$NAMESPACE" -w   # wait for the worker pod to reach Running
  ```

  Check the group's structural ceiling first (`kubectl get raycluster verl-cluster -n
  "$NAMESPACE" -o yaml` — the `workerGroupSpecs[0].maxReplicas` this cluster was created
  with) before requesting more than 1; this recipe assumes exactly one 8-GPU worker.

## 1. Cluster setup

A fresh worker pod reverts to the deployment manifest's older `verl` commit pin and lacks the
`llm_d_rl_common` fix — redo `LLMD_KUBERAY_SMOKE_TEST.md` §1.2-1.5 (verl commit alignment,
`uni_agent` install, `swebench`/`TransferQueue`/`llm_d_rl_common` deps, import check) against
the new worker pod. Then land this doc's new files the same way `uni_agent` itself is landed
(rsync + `kubectl cp` from your local checkout):

```bash
HEAD=$(kubectl get pod -n "$NAMESPACE" -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')
WORKER=$(kubectl get pod -n "$NAMESPACE" -l ray.io/node-type=worker -o jsonpath='{.items[0].metadata.name}')

for POD in "$HEAD" "$WORKER"; do
  CONTAINER=$([ "$POD" = "$HEAD" ] && echo ray-head || echo ray-worker)
  kubectl cp examples/quickstart/training/train_qwen3_4b_llmd_ab.sh \
    "$NAMESPACE/$POD:/tmp/uni_agent_src/examples/quickstart/training/train_qwen3_4b_llmd_ab.sh" -c "$CONTAINER"
  kubectl cp examples/quickstart/training/task_config_react_ab.yaml \
    "$NAMESPACE/$POD:/tmp/uni_agent_src/examples/quickstart/training/task_config_react_ab.yaml" -c "$CONTAINER"
  kubectl cp examples/quickstart/training/runtime_env_reqlog.yaml \
    "$NAMESPACE/$POD:/tmp/uni_agent_src/examples/quickstart/training/runtime_env_reqlog.yaml" -c "$CONTAINER"
done
```

### 1.1 Apply the dual-DinD image fix proactively

Both pods run **independent** Docker daemons with independently cached images (see the eval
smoke test's §1.9 for the full explanation — a Ray task can land on either node). Rather than
waiting for a training run to fail on a missing package, pre-pull and fix every image on both
pods up front (§2.3 below has the exact image list once the dataset is preprocessed).

### 1.2 Pin `swebench` — do not install it unpinned

`uni_agent/tasks/swe_bench/reward.py` and `uni_agent/tasks/swe_rebench/reward.py` both import
`swebench.harness.test_spec.python`, a module `swebench` removed in its `5.0.0` restructuring.
An unpinned `pip install swebench` (as `LLMD_KUBERAY_SMOKE_TEST.md` used to say) grabs whatever
is latest and breaks reward scoring for every session with `ModuleNotFoundError: No module
named 'swebench.harness.test_spec'` — every rollout still completes, only scoring fails, which
then surfaces confusingly downstream as `AssertionError: number of items:[0] < k_partitions:[N]`
rather than the real import error. Install `swebench==4.1.0` explicitly (already fixed in the
eval smoke test's own §1.4).

### 1.3 The llm-d arm needs an EPP binary that supports `--allow-experimental-plugins`

The llm-d-rl manifest's `ray-cluster.yaml.tmpl` fetches the EPP binary at head-pod start from a
pinned `EPP_IMAGE` tag (`ghcr.io/llm-d/llm-d-router-endpoint-picker-dev:<commit>`) into
`/opt/llm-d-bins/epp`. `llm_d_rl_common.router_stack.start_epp` unconditionally launches it with
`--allow-experimental-plugins` — a flag that's been present in every `llm_d_rl_common` commit
checked (both `main` and the manifest's own pinned commit), so this is **not** a `llm_d_rl_common`
version to re-pin around; it's the EPP binary image tag itself being older than that flag.
Symptom: the llm-d arm's job fails with `RuntimeError: Timed out after 120.0s waiting for
127.0.0.1:9003` (EPP's health port never comes up — `/tmp/epp.log` on the head pod shows it
printed its `--help` usage and exited on `unknown flag: --allow-experimental-plugins`).

Fix: bump `EPP_IMAGE` to a tag that supports the flag (confirmed working:
`ghcr.io/llm-d/llm-d-router-endpoint-picker-dev:95625abeed826accc4dfa7903ef34a4d369830d8`) and
re-extract the binary. Two things need doing — patching the RayCluster spec so future pod
recreations pick it up, and hot-swapping the binary on the currently-running head pod (the init
container only runs at pod start, so the spec patch alone doesn't fix an already-running pod):

```bash
NEW_EPP_IMAGE="ghcr.io/llm-d/llm-d-router-endpoint-picker-dev:95625abeed826accc4dfa7903ef34a4d369830d8"

# 1. Patch the RayCluster spec (future pod recreations).
kubectl -n "$NAMESPACE" patch raycluster verl-cluster --type='json' \
  -p="[{\"op\":\"replace\",\"path\":\"/spec/headGroupSpec/template/spec/initContainers/0/env/0/value\",\"value\":\"$NEW_EPP_IMAGE\"}]"

# 2. Hot-swap the binary on the currently-running head pod.
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c "
  docker pull $NEW_EPP_IMAGE
  cid=\$(docker create $NEW_EPP_IMAGE)
  docker cp \"\$cid:/app/epp\" /opt/llm-d-bins/epp
  docker rm \"\$cid\"
  chmod +x /opt/llm-d-bins/epp
"
```

Verify with `docker exec ... /opt/llm-d-bins/epp --help 2>&1 | grep experimental` — the flag
should be listed. Only the head group's init container fetches EPP in this deployment; the
worker group has no equivalent env var to patch (EPP always runs head-side).

## 2. Preprocess the datasets (head pod only)

`uni_agent.tasks.swe_rebench.preprocess` pulls the raw `nebius/SWE-rebench` `split="filtered"`
dataset — **not** the same artifact as `swe_rebench_filtered_1150.parquet` referenced by the
other training scripts/docs in this directory (that's a separately-hosted, pre-curated HF
dataset, `dyyyyyyyy/swe-rebench-filtered-1150`, not reproducible by this repo's checked-in
preprocessor). This A/B comparison doesn't need that exact curation — only a consistent slice
used identically by both arms — so it uses a smaller, distinctly-named local slice instead.

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cd /tmp/uni_agent_src
python3 -m uni_agent.tasks.swe_rebench.preprocess \
    --local-save-dir /tmp/verl/data/uni_agent --max-instances 64
cp /tmp/verl/data/uni_agent/swe_rebench_filtered.parquet \
   /tmp/verl/data/uni_agent/swe_rebench_ab_train.parquet
python3 -m uni_agent.tasks.swe_bench.preprocess \
    --local-save-dir /tmp/verl/data/uni_agent --max-instances 16
'
```

(If exact parity with the production `dyyyyyyyy/swe-rebench-filtered-1150` dataset is wanted
later, load it directly via `datasets.load_dataset("dyyyyyyyy/swe-rebench-filtered-1150", ...)`
in place of `nebius/SWE-rebench` — not needed for this comparison.)

### 2.1 Copy this doc's task config into place

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cp /tmp/uni_agent_src/examples/quickstart/training/task_config_react_ab.yaml \
   /tmp/verl/data/uni_agent/task_config_react_ab.yaml
'
```

### 2.2 Pre-pull + fix images on both pods

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- python3 -c "
import pandas as pd
for f in ['swe_rebench_ab_train.parquet', 'swe_bench_verified.parquet']:
    df = pd.read_parquet(f'/tmp/verl/data/uni_agent/{f}')
    for _, row in df.iterrows():
        print(row['extra_info']['tools_kwargs']['task']['sandbox']['image'])
" | sort -u > /tmp/ab_images.txt

cat > /tmp/image-fix.Dockerfile <<'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
RUN sed -i 's/archive\.ubuntu\.com/azure.archive.ubuntu.com/g; s/security\.ubuntu\.com/azure.archive.ubuntu.com/g' /etc/apt/sources.list \
 && apt-get update && apt-get install -y tmux
EOF

for POD in "$HEAD" "$WORKER"; do
  CONTAINER=$([ "$POD" = "$HEAD" ] && echo ray-head || echo ray-worker)
  kubectl cp /tmp/ab_images.txt "$NAMESPACE/$POD:/tmp/ab_images.txt" -c "$CONTAINER"
  kubectl cp /tmp/image-fix.Dockerfile "$NAMESPACE/$POD:/tmp/image-fix.Dockerfile" -c "$CONTAINER"
  kubectl exec -n "$NAMESPACE" "$POD" -c "$CONTAINER" -- bash -c '
    while read -r img; do
      docker pull "$img" || true
      docker build --build-arg BASE_IMAGE="$img" -t "$img" -f /tmp/image-fix.Dockerfile /tmp || echo "FAILED: $img"
    done < /tmp/ab_images.txt
  '
done
```

Pre-pulling/fixing up to ~80 multi-GB images on both daemons is a one-time, per-cluster-
provisioning cost (tens of minutes) — both arms below share the same parquet files and image
set.

## 3. Running the A/B comparison

Both arms use the same script; only `ROUTING_ARM` differs, so every other Hydra override
(model, batch size, response length, GRPO group size, task config) is identical by
construction.

### 3.1 Vanilla arm

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cd /tmp/uni_agent_src
TASK_CONFIG=/tmp/verl/data/uni_agent/task_config_react_ab.yaml \
ROUTING_ARM=vanilla \
bash examples/quickstart/training/train_qwen3_4b_llmd_ab.sh
'
```

### 3.2 llm-d-router arm

Same command, plus `RUNTIME_ENV` pointed at the reqlog-capturing runtime env (see §5.2) so
per-request EPP routing evidence is captured during training:

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c '
cd /tmp/uni_agent_src
TASK_CONFIG=/tmp/verl/data/uni_agent/task_config_react_ab.yaml \
RUNTIME_ENV=examples/quickstart/training/runtime_env_reqlog.yaml \
ROUTING_ARM=llmd \
bash examples/quickstart/training/train_qwen3_4b_llmd_ab.sh
'
```

`ray job submit --no-wait` returns immediately; monitor via `ray job list` /
`ray job logs <job-id>` on the head pod, or `ray status` for GPU utilization.

## 4. Verifying GRPO is actually stepping (not just rollout succeeding)

The training driver shares a lot of machinery with the eval-only smoke test's driver (same
Gateway/Task/Sandbox rollout stack). Before trusting any comparison, confirm on **each** arm's
run, in this order:

1. **Driver/job log shows `verl.trainer.ppo`-level training-loop lines** — distinct from the
   eval smoke test's log, which only ever shows gateway/rollout lines and a final "inference
   summary" with no actor-update step.
2. **A `global_step` counter increments** past 0 and past 1.
3. **`actor/pg_loss` and `actor/grad_norm` appear in the logged metrics and are non-NaN** —
   the strongest signal `update_actor` actually ran. A run showing only rollout/gateway timing
   and reward, with no `actor/*` keys, means GRPO never stepped.
4. **The resolved Hydra config dump at job start shows `algorithm.adv_estimator: grpo`** — not
   a silently-defaulted `gae` from a typo'd override key path.
5. **A checkpoint actually lands** under `<CKPTS_DIR>` at the first `save_freq=5` boundary —
   the most concrete evidence of a completed actor-update-and-save cycle.

## 5. Result logs

### 5.1 Checkpoints and per-session logs

```text
/tmp/verl/ckpts/Uni-Agent-Qwen3-4B-fsdp-ab/<vanilla|llmd>_<timestamp>_exp/
/tmp/verl/logs/Uni-Agent-Qwen3-4B-fsdp-ab/<vanilla|llmd>_<timestamp>_exp/
```

Per-session agent transcripts/trajectories under the logs dir follow the same
`session-sample-<i>-rollout-<j>-<uuid>/` layout as the eval smoke test's `--log-dir`.

### 5.2 Per-request EPP routing evidence (llm-d arm only)

`runtime_env_reqlog.yaml` sets `VERL_REQLOG_DIR=/tmp/reqlog` via the runtime env's `env_vars`
block — the job-submission equivalent of the eval smoke test's `ray.init` monkey-patch wrapper
(that wrapper doesn't apply here since `ray job submit` manages Ray init internally, not a bare
driver script). Confirmed working (propagates to the actor running `EPPLLMClient.generate()`)
on this cluster: after the llm-d run completes at least one training step, reqlog files are
non-empty:

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- bash -c 'ls -la /tmp/reqlog/ && cat /tmp/reqlog/*.jsonl'
```

If every file is empty or the directory doesn't exist, the runtime env's `env_vars` didn't
reach the actor — fall back to exporting `VERL_REQLOG_DIR` in the shell `ray job submit` itself
runs in, and re-check.

**Reqlog files split across both pods — merge both before analyzing.** `GATEWAY_COUNT`
`_GatewayActor` processes are spawned, but Ray can schedule any of them on either the head or
the worker node (same class of gotcha as the dual-DinD image issue in the eval smoke test's
§1.9). Each actor's `open_reqlog()` writes to `VERL_REQLOG_DIR` on *its own* node's local
filesystem — head and worker pods don't share one. Checking only the head pod's `/tmp/reqlog/`
silently undercounts: with `GATEWAY_COUNT=4`, expect up to 4 distinct `reqlog-<pid>.jsonl`
files, but some may only ever exist on the worker pod. Confirm which node each gateway actor
landed on by grepping the driver log (`$JOBID` is the `raysubmit_...` ID printed when the run
was launched, e.g. via `ray job list` if not already at hand) — actors on the worker are tagged
`ip=<worker-ip>`, actors on the head have no `ip=` suffix:

```bash
kubectl exec -n "$NAMESPACE" "$HEAD" -c ray-head -- ray job logs "$JOBID" 2>&1 | grep -oE "_GatewayActor pid=[0-9]+(, ip=[0-9.]+)?" | sort -u
```

Then pull the worker's `/tmp/reqlog/` down too and merge both directories before computing
endpoint distributions or request totals:

```bash
kubectl cp "$NAMESPACE/$WORKER:/tmp/reqlog" ./reqlog-worker -c ray-worker
kubectl cp "$NAMESPACE/$HEAD:/tmp/reqlog" ./reqlog-head -c ray-head
cat ./reqlog-head/*.jsonl ./reqlog-worker/*.jsonl > merged_reqlog.jsonl
```

The eval smoke test's own `SUMMARY.md` example (§ "Caveat: head/worker log merging") already
does exactly this for its reqlog collection — the same merge is required here, and is easy to
miss since a partial (head-only) reqlog still looks superficially valid (non-empty, well-formed
JSON, plausible-looking endpoint spread) while silently only covering the actors that happened
to land on one node.

## 6. What to compare

- **Per-step rollout-phase wall-clock** — the portion of each `colocate_async` step spent in
  rollout; this is what routing should most directly affect. Grep the driver/job log for
  per-phase timing metrics after the first completed step.
- **Reward / resolved-rate curves at matched step numbers** — per the eval smoke test's own
  reward-parity finding, these should track closely between arms; a large early divergence is
  more likely a setup bug (e.g. an arm silently not routing through EPP) than a genuine
  training-dynamics difference.
- **Validation resolved-rate on SWE-Bench Verified** at each `test_freq=5` checkpoint.
- **Total wall-clock per epoch / to a fixed step count** — the top-line A/B number, amortized
  over many steps rather than one rollout batch.

_Results to be added after both arms have been run._

## 7. Open risks

- **DinD/host-CPU contention is the likelier first bottleneck, not GPU memory.** GPU-memory
  math is comfortable at this model size (Qwen3-4B + 4 vLLM replicas on 8x H200 is a small
  fraction of 141GB/GPU, and `colocate_async` sleeps rollout replicas during the actor's train
  step by design). But 32 concurrent real Docker-in-Docker sandbox sessions (each running a
  repo's test suite) sharing one node's DinD daemon alongside FSDP training and 4 vLLM engines
  is real, untested contention. If the vanilla arm shows session timeouts or DinD-related
  failures, lower `CONCURRENCY`/batch size identically on both arms before trusting any
  wall-clock comparison — such contention is routing-agnostic noise that could otherwise be
  misattributed to EPP overhead.
- **`gpu_memory_utilization=0.6` is reasoned from first principles**, not empirically validated
  at this exact model+topology. Watch the first vLLM engine startup log on the very first run
  for an OOM/allocation failure (a loud, immediate Ray actor crash, easy to spot).
- **The reqlog injection mechanism (§5.2) is unproven** for a `ray job submit`-launched run —
  verify it before relying on it as evidence EPP routed requests during training.

## 8. Cleanup

Same as the eval smoke test's §4 — remove stray sandbox containers and reqlog files between
runs; scale `fsdp-workers` back to 0 when done training to release the GPU node.
