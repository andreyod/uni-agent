"""Parallel agent inference over a verl-launched engine, routed through llm-d (or vanilla verl).

Same driver as ``parallel_infer_verl.py`` (run each row's task through the *exact* training
rollout stack, report the mean ``rm_score``), but the rollout `agent_loop_manager_class` is a
flag: point it at ``uni_agent.framework.entry.AgentFrameworkRolloutAdapter`` (vanilla verl
routing) or ``uni_agent.framework.llmd_bridge.LlmdRouterAgentFramework`` (llm-d EPP routing) to
run either arm of an A/B comparison with everything else held fixed. See
``uni_agent/framework/llmd_bridge.py`` for how the llm-d routing is wired in.

Routing only has something to route across when there is more than one vLLM replica: pick
``--tensor-parallel-size`` well below ``--n-gpus-per-node`` (e.g. tp=2 against 8 GPUs -> 4
replicas) so the two arms can actually differ.

Example (single 8-GPU node, 4 replicas, llm-d EPP routing)::

    python examples/inference/parallel_infer_verl_llmd.py \
        --data-path ~/data/swe_agent/swe_bench_verified.parquet \
        --model-path ~/models/Qwen3-Coder-30B-A3B-Instruct \
        --tool-parser qwen3_coder --n-gpus-per-node 8 --tensor-parallel-size 2 \
        --task-config examples/inference/task_config.yaml \
        --agent-loop-manager-class uni_agent.framework.llmd_bridge.LlmdRouterAgentFramework \
        --epp-config-file /etc/llmd-configs/epp-config.yaml \
        --epp-endpoints-file /tmp/epp-endpoints.yaml \
        --n 4 --limit 8

Run the same command with ``--agent-loop-manager-class uni_agent.framework.entry.AgentFrameworkRolloutAdapter``
(and no EPP flags) for the vanilla-verl baseline.
"""

import logging
import os
import time
from uuid import uuid4

import ray
from datasets import load_dataset
from omegaconf import OmegaConf

try:
    import transfer_queue as tq
except ImportError:  # fall back to verl's shim (mock raises a clear error if TQ is missing)
    from verl.utils.transferqueue_utils import tq

from examples.inference.parallel_infer_verl import (
    PARTITION_ID,
    _build_prompts,
    _read_rm_scores,
    _report,
    build_arg_parser,
    init_config,
)
from uni_agent.tasks import TaskConfigResolver
from verl.utils.import_utils import load_class_from_fqn
from verl.workers.rollout.llm_server import LLMServerManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

_DEFAULT_AGENT_LOOP_MANAGER_CLASS = "uni_agent.framework.entry.AgentFrameworkRolloutAdapter"


def add_llmd_args(parser) -> None:
    parser.add_argument(
        "--agent-loop-manager-class",
        default=_DEFAULT_AGENT_LOOP_MANAGER_CLASS,
        help=(
            "FQN of the agent_loop_manager_class to construct. Use the default for vanilla verl "
            "routing, or uni_agent.framework.llmd_bridge.LlmdRouterAgentFramework for llm-d EPP "
            "routing (requires --epp-config-file and the llm_d_rl_verl_integration package)."
        ),
    )
    parser.add_argument(
        "--llmd-manager-fqn",
        default=None,
        help=(
            "FQN of the llm_d_rl_verl_integration AgentLoopManager subclass the llm-d bridge "
            "wraps (default: llm_d_rl_verl_integration.llmd_epp.agent_loop_manager."
            "LlmdRouterAgentLoopManager). Ignored unless --agent-loop-manager-class is the bridge."
        ),
    )
    parser.add_argument(
        "--epp-config-file",
        default=None,
        help="Path to the EPP config YAML (actor_rollout_ref.rollout.custom.epp_config_file).",
    )
    parser.add_argument(
        "--epp-endpoints-file",
        default="/tmp/epp-endpoints.yaml",
        help="Path EPP writes discovered vLLM replica endpoints to.",
    )


def main() -> None:
    parser = build_arg_parser(
        description="Parallel agent inference over a verl-launched engine, routed via llm-d or vanilla verl."
    )
    add_llmd_args(parser)
    args = parser.parse_args()

    ray.init()

    resolver = TaskConfigResolver.from_file(args.task_config)
    served_model_name = args.served_model_name or os.path.basename(os.path.expanduser(args.model_path).rstrip("/"))

    dataset = load_dataset("parquet", data_files=args.data_path, split="train")
    samples = dataset.to_list()
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        logger.warning("no samples selected; exiting")
        return
    n = max(1, args.n)

    task_configs = list(resolver.defaults_by_name.values())
    logger.info(f"loaded {len(samples)} prompts (x n={n} sessions each) from {args.data_path}")

    logger.info("initializing configuration, TransferQueue, and LLMServerManager...")
    config = init_config(args, task_configs=task_configs, served_model_name=served_model_name)

    if args.epp_config_file:
        OmegaConf.update(
            config,
            "actor_rollout_ref.rollout.custom.agent_framework.llmd_manager_fqn",
            args.llmd_manager_fqn
            or "llm_d_rl_verl_integration.llmd_epp.agent_loop_manager.LlmdRouterAgentLoopManager",
            force_add=True,
        )
        OmegaConf.update(
            config, "actor_rollout_ref.rollout.custom.epp_config_file", args.epp_config_file, force_add=True
        )
        OmegaConf.update(
            config, "actor_rollout_ref.rollout.custom.epp_endpoints_file", args.epp_endpoints_file, force_add=True
        )

    tq.init(config.transfer_queue)
    llm_server_manager = LLMServerManager.create(config=config)

    logger.info(f"constructing agent_loop_manager_class={args.agent_loop_manager_class!r}")
    agent_loop_manager_cls = load_class_from_fqn(args.agent_loop_manager_class, description="agent loop manager")
    adapter = agent_loop_manager_cls.create(
        config=config,
        llm_client=llm_server_manager.get_client(),
    )

    uids = [str(uuid4()) for _ in samples]
    prompts = _build_prompts(samples, uids)
    logger.info("starting inference...")
    begin_time = time.time()
    adapter.generate_sequences_and_wait(prompts)
    wall = time.time() - begin_time

    read = _read_rm_scores(uids, partition_id=PARTITION_ID)
    _report(read, wall=wall, num_prompts=len(samples), n=n, args=args, served_model_name=served_model_name)


if __name__ == "__main__":
    main()
