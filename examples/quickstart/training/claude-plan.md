# GRPO A/B training: llm-d-router vs. vanilla verl routing on SWE-reBench

## Context

The eval-only rollout comparison (`examples/inference/parallel_infer_verl_llmd.py` +
`examples/inference/LLMD_KUBERAY_SMOKE_TEST.md`) already proved the llm-d bridge
(`uni_agent/framework/llmd_bridge.py`'s `LlmdRouterAgentFramework`) works end-to-end and
that EPP genuinely routes requests (reqlog-verified) with reward parity vs. vanilla verl.
The smoke-test doc's own closing note anticipates the next step: "To compare under real
training, wire the same `--agent-loop-manager-class` values into a `verl.trainer.main_ppo`
recipe instead." This plan is that step — running actual GRPO RL training (not just
rollout) on SWE-reBench, A/B'd between vanilla-verl routing and llm-d-router routing.

**Why this is mostly wiring, not new integration work**: GRPO is just
`algorithm.adv_estimator=grpo` on the same `verl.trainer.main_ppo` entrypoint used for PPO —
no separate trainer class. `LlmdRouterAgentFramework` already satisfies the exact same
`.create(config, llm_client, teacher_client, reward_loop_worker_handles)` contract that
verl's training loop calls (`verl/verl/trainer/main_ppo.py` TaskRunnerV1,
`verl/verl/trainer/ppo/ray_trainer.py`, `verl/verl/experimental/one_step_off_policy/ray_trainer.py`),
identically to how the eval-only driver calls it. So the llm-d arm of a real training run
needs exactly: swap `actor_rollout_ref.rollout.agent.agent_loop_manager_class` to the bridge
class, and add `actor_rollout_ref.rollout.custom.{epp_config_file,epp_endpoints_file}`.
SWE-reBench task support (`uni_agent/tasks/swe_rebench/`) is already fully implemented and
registered. No training + llm-d example exists anywhere in the repo yet — this is genuinely
new but small in surface area.

**Critical constraint driving most of the design below**: all three existing training
recipes in `examples/quickstart/training/` (`train_qwen3_moe.sh`, `train_qwen3p5_dense.sh`,
`train_npu_qwen3_moe.sh`) target multi-node (8–16 nodes × 8 GPUs), the Megatron backend
(`--config-name=ppo_megatron_trainer`, needs `mbridge`), 128K-token response budgets, and
256–1024-session concurrency. None of that fits our cluster: KubeRay `verl-cluster`
(namespace `andreyo-rl`, `KUBECONFIG=/home/andreyo/llmd/coreweave/kermit.conf`) has exactly
one 8×H200 worker node as its structural ceiling (`fsdp-workers` group's `maxReplicas: 1`;
currently scaled to 0 and needs restoring to 1), plus a head pod. The worker group's own name
(`fsdp-workers`) and verl's `ppo_trainer` config-name default (`model_engine: dp` → FSDP,
already proven working by the eval smoke test's `parallel_infer_verl.py`) confirm FSDP is the
right backend — not Megatron. Only `Qwen3-4B` is baked into this cluster's worker
`postStart` hook (downloads `Qwen/Qwen3-4B`), so that's the model. Every multi-node script's
sizing (response length, concurrency, batch size, Megatron parallelism knobs) must be
rederived from scratch for one node, not copied.

## Design decisions

- **One new script, one arm-switch env var** (`ROUTING_ARM=vanilla|llmd`), not two separate
  scripts — mirrors how `parallel_infer_verl_llmd.py` made the eval driver support both arms
  via one flag. Guarantees every non-routing knob (batch size, response length, model, task
  config, seed) stays byte-identical between arms by construction; only the
  `agent_loop_manager_class` value and two llm-d-only Hydra keys differ.
- **FSDP backend** (`--config-name=ppo_trainer`, the default — not `ppo_megatron_trainer`).
  Drop every Megatron-only override (`TP/PP/CP/EP/ETP`, `USE_MBRIDGE`, `megatron.*`,
  `override_transformer_config.*`, `router_replay.*`) — these keys don't exist under the
  `dp_actor`/`dp_ref` FSDP path and Hydra raises `ConfigKeyError` if left in. A 4B model needs
  no actor-side model parallelism; full 8-way FSDP sharding is trivial at this size.
- **4 vLLM replicas** (`tensor_model_parallel_size=2` against `n_gpus_per_node=8`) — reuses
  exactly the topology already validated by the eval smoke test, giving EPP something
  meaningful to route across without collapsing to 1 replica (which would make the two arms
  equivalent by construction).
- **Single-node-sized budgets, not multi-node numbers**: `max_prompt_length=6144`,
  `max_response_length=18432` (24576 total — between the smoke test's flat 16384 and
  production's 131072), `gpu_memory_utilization=0.6`, `GATEWAY_COUNT=4`, `CONCURRENCY=32`,
  `train_prompt_bsz=8`, `n_resp_per_prompt=8` (GRPO group size, unchanged from existing
  scripts — group size drives advantage normalization, not GPU memory), `total_epochs=3`,
  `test_freq=save_freq=5`. This run's purpose is measuring routing effect on wall-clock and
  reward-parity, not achieving a converged policy.
- **New task config** (`provider: docker`, not `vefaas` — reuse the smoke test's
  no-credentials local DinD path) sized to match: `max_total_tokens: 24576`, `max_steps: 60`,
  `runtime_timeout: 3600`.
- **Training dataset**: `uni_agent.tasks.swe_rebench.preprocess` pulls `nebius/SWE-rebench`
  split="filtered" and writes `swe_rebench_filtered.parquet` — **not** the
  `swe_rebench_filtered_1150.parquet` the existing scripts/docs reference (that's a
  separately-hosted, pre-curated HF dataset `dyyyyyyyy/swe-rebench-filtered-1150`, not
  reproducible by this repo's checked-in preprocessor). Decision: don't try to reproduce the
  curated 1150-sample set — an A/B routing comparison only needs a consistent slice used
  identically across both arms, not production-quality curation. Use
  `--max-instances 64`, save as a distinctly-named `swe_rebench_ab_train.parquet` so it's
  never confused with the real production dataset if both exist on the same pod later.
- **New standalone doc** (`examples/quickstart/training/LLMD_GRPO_AB_TRAINING.md`), not an
  edit to `LLMD_KUBERAY_SMOKE_TEST.md` (explicitly eval-only in scope) or
  `docs/source/quickstart/rl-training.md` (two production multi-node Megatron recipes with a
  Case 1/Case 2 structure this single-node FSDP recipe doesn't cleanly fit). Cross-link both
  ways with one sentence each.

## Files to create

1. **`examples/quickstart/training/train_qwen3_4b_llmd_ab.sh`** (new) — the A/B GRPO launch
   script. Structure: `ROUTING_ARM` case-switch sets `agent_loop_manager_class` (and, only for
   `llmd`, adds `++actor_rollout_ref.rollout.custom.epp_config_file`/`epp_endpoints_file`
   overrides via a bash array spliced into the `ray job submit` command); everything else
   (model path, dataset paths, GRPO/FSDP/rollout Hydra overrides per the sizing above) is
   identical between arms. Base structure follows `train_qwen3_moe.sh`'s shape (env-var
   defaults block, then one `ray job submit --no-wait --runtime-env $RUNTIME_ENV -- python3
   -m verl.trainer.main_ppo ...` invocation) but with `--config-name=ppo_trainer`, no
   Megatron block, and the single-node numbers above. `EXP_NAME` defaults to
   `${ROUTING_ARM}_$(date +%Y%m%d%H%M)_exp` so both arms' checkpoints/logs never collide.
2. **`examples/quickstart/training/task_config_react_ab.yaml`** (new) — adapted from
   `examples/quickstart/training/task_config_react.yaml`: same `swe_bench`/`swe_rebench`
   entries and ReAct agent/tool shape, but `sandbox.provider: docker` (not `vefaas`) and
   `max_total_tokens: 24576`/`max_steps: 60`/`runtime_timeout: 3600` (not production's
   131072/200/7200).
3. **`examples/quickstart/training/runtime_env_reqlog.yaml`** (new, llm-d-arm-only) — copy of
   `examples/inference/runtime_env.yaml` plus `env_vars.VERL_REQLOG_DIR: "/tmp/reqlog"`, since
   `ray job submit --runtime-env <file>` is the injection point for a job-submission launch
   (the smoke test's `ray.init` monkey-patch wrapper doesn't apply here — training launches
   via `ray job submit`, not a bare driver script calling `ray.init()` directly). **Needs
   empirical verification on the first llm-d run** — confirm `/tmp/reqlog/*.jsonl` is
   non-empty after a few steps; if the runtime env's `env_vars` doesn't propagate to the
   specific actor running `EPPLLMClient.generate()`, fall back to exporting the var in the
   shell `ray job submit` runs in.
4. **`examples/quickstart/training/LLMD_GRPO_AB_TRAINING.md`** (new doc) — structural sibling
   of `LLMD_KUBERAY_SMOKE_TEST.md`: prerequisites → one-time cluster setup → per-arm run
   commands → result-artifact walkthrough (driver log training-loop lines, actor loss/reward
   curves, checkpoints, reqlog) → cleanup. Cross-link from both existing docs.

No changes to `uni_agent/framework/llmd_bridge.py`, `uni_agent/framework/entry.py`,
`uni_agent/tasks/swe_rebench/preprocess.py`, or any existing training script — purely
additive.

## Execution steps (against the live cluster)

1. **Scale `fsdp-workers` back up** (currently 0/0/0 replicas): patch the RayCluster's
   worker group to `replicas=minReplicas=maxReplicas=1` (its structural ceiling), wait for
   the worker pod, confirm via `ray status` (1 node, 0/8 GPU used).
2. **Re-run `LLMD_KUBERAY_SMOKE_TEST.md` §1 setup** against the fresh worker pod (new pod →
   old verl commit pin, old `llm_d_rl_verl_integration` install, no `llm_d_rl_common`):
   align verl commit on both pods, rsync+install `uni_agent` (incl. `llmd_bridge.py`) and
   this plan's new files on both pods, install `swebench`/`TransferQueue`/`llm_d_rl_common`
   deps, verify imports.
3. **Preprocess datasets** on the head pod: `uni_agent.tasks.swe_rebench.preprocess
   --max-instances 64` → copy to `swe_rebench_ab_train.parquet`; `uni_agent.tasks.swe_bench.preprocess
   --max-instances 16` for validation.
4. **Pre-pull + proactively fix images on both pods' independent DinD daemons** — apply the
   already-known tmux/apt-mirror Dockerfile fix to every image up front this time, rather than
   discovering the dual-DinD gotcha reactively again.
5. **Run the vanilla arm**: `ROUTING_ARM=vanilla bash examples/quickstart/training/train_qwen3_4b_llmd_ab.sh`.
   Verify GRPO is actually stepping (not just rollout succeeding) before trusting anything
   downstream: driver log shows `verl.trainer.ppo.ray_trainer`-level training-loop lines (not
   just gateway/rollout lines), `global_step` increments past 0/1, `actor/pg_loss` and
   `actor/grad_norm` appear and are non-NaN, resolved `algorithm.adv_estimator` in the config
   dump reads `grpo`, and a checkpoint actually lands under `${CKPTS_DIR}` at the first
   `save_freq=5` boundary.
6. **Run the llm-d arm**: `ROUTING_ARM=llmd bash examples/quickstart/training/train_qwen3_4b_llmd_ab.sh`,
   with `RUNTIME_ENV` pointed at the new `runtime_env_reqlog.yaml` to capture EPP routing
   evidence. Same verification checklist as step 5, plus confirming `/tmp/reqlog/*.jsonl` is
   non-empty.
7. **Compare**: per-step rollout-phase wall-clock, reward/resolved-rate curves at matched step
   numbers (should track closely between arms per the eval smoke test's reward-parity
   finding — a large early divergence more likely indicates a setup bug, e.g. an arm silently
   not routing through EPP, than a real training-dynamics difference), validation resolved-rate
   on SWE-Bench Verified at each `test_freq` checkpoint, total wall-clock per epoch.
8. **Write `LLMD_GRPO_AB_TRAINING.md`** capturing the actual commands run, real log excerpts,
   and final comparison numbers — mirroring how `LLMD_KUBERAY_SMOKE_TEST.md` was written after
   its own runs succeeded, not before.

## Open risks to watch (not blocking, but call out explicitly)

- **DinD/host-CPU contention, not GPU memory, is the likelier first bottleneck.** GPU-memory
  math is comfortable (141GB×8=1128GB total; a 4B model + 4 vLLM replicas is a small fraction;
  `colocate_async` sleeps rollout replicas during the actor's train step by design). But 32
  concurrent real Docker-in-Docker sandbox sessions (each running a repo's test suite) sharing
  one node's DinD daemon alongside FSDP training and 4 vLLM engines is real, untested
  contention. If the vanilla arm shows session timeouts or DinD-related failures, fix by
  lowering `CONCURRENCY`/batch size — applied identically to both arms — before trusting any
  wall-clock comparison, since such contention is routing-agnostic noise that could otherwise
  be misattributed to EPP overhead.
- **`gpu_memory_utilization=0.6` is reasoned from first principles, not empirically validated**
  at this exact model+topology by the prior eval smoke test. Watch the first vLLM engine
  startup log for an OOM/allocation failure (a loud, immediate Ray actor crash, easy to spot)
  on the very first run of either arm.
- **The reqlog injection mechanism for a `ray job submit`-launched run is unproven** — the
  smoke test's `ray.init` monkey-patch doesn't apply to a job-submission launch. Verify
  `runtime_env.yaml`'s `env_vars` propagates correctly on the first llm-d run before relying
  on it for the "proof EPP routed requests during training" evidence.

## Verification

End-to-end: both arms complete at least through the first `save_freq`/`test_freq` boundary
with checkpoints on disk, non-NaN actor loss, an incrementing `global_step`, and (llm-d arm)
non-empty reqlog files. Compare resolved-rate curves and per-step wall-clock between arms at
matched step numbers per the plan above, and write up the real results in the new doc.
