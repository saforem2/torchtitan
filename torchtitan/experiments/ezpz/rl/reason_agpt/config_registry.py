# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""GRPO+LoRA-on-XPU config for AuroraGPT-2B GSM8K chain-of-thought (Stage 2 of the
CoT plan, docs/production/rl/plans/cot.md).

Thin ezpz overlay: imports the UPSTREAM ``torchtitan.rl`` engine and
backs it with OUR ``ezpz.agpt`` model (``model_registry("2b-rl")``).
Nothing in ``experiments/rl/`` or core is modified. Sibling of
``alphabet_sort_agpt/`` -- same structure and validated XPU knobs, but the task is
GSM8K CoT: the model reasons inside ``<think></think>`` and answers inside
``<answer>\\boxed{}</answer>``, scored by a componentized reward.

Invoke via the arbitrary-dotted-path ``--module`` branch of the ConfigManager:

    python -m torchtitan.experiments.ezpz.rl.train_upstream \\
        --module torchtitan.experiments.ezpz.rl.reason_agpt \\
        --config rl_grpo_lora_agpt_2b_gsm8k_easy \\
        --hf_assets_path <staged Stage-1 cold-start ckpt dir w/ gemma chat_template>

Validated knobs baked in (from the alphabet_sort_agpt 3-way study + the CoT plan's
"copy the XPU knobs verbatim" list):
  - fp32 generation: THE fix -- agpt-2b through vLLM in bf16 emits gibberish
    (large vocab/ffn -> rounding flips greedy argmax). Was
    ``generator.model_dtype="float32"``; the generator now mirrors
    ``precision.param_dtype`` (#5776), so ``AGPT_RL_PRECISION`` sets it to float32.
  - LoRA (``target_modules=["wqkv","wo"]``, ``alpha=2*rank``) + ``LMHeadCastConverter``
    fp32 head (RL logprob/KL math needs fp32 logits).
  - the ``2b-rl`` fused-QKV flavor (vocab 256000).
  - FlexInnerAttention ``max_autotune=False`` (XPU OUT_OF_RESOURCES on the backward).
  - dense componentized reward (0.05 format + 0.05 extractable + 0.20 dense
    closeness + 0.70 exact-match) -- the ceiling-attack lesson applied to GSM8K.
  - difficulty curriculum via the dataset's ``max_steps`` (easy subset -> more
    MIXED groups -> denser GRPO gradient).
  - ``group_size=4`` (num_generations 4; the CoT plan's Path B knob) with GRPO
    std-normalized advantage.

EOS / stop handling: the controller fills ``sampling.stop_token_ids`` from
``renderer.get_stop_token_ids()``. ``DefaultRendererConfig`` does not infer the
AuroraGPT-2B ``<end_of_turn>`` boundary from this tokenizer, so the config wraps
it with ``ExtraStopTokensRendererConfig(extra_stop_token_ids=(1, 107))``: eos
``</s>``=1 plus ``<end_of_turn>``=107. Without this explicit contract, vLLM
continues after a complete answer until ``max_tokens`` and every rollout is
classified as truncated with zero reward. ``enable_thinking`` remains off (the
gemma/"auto" renderer has no reasoning channel -- reasoning is prompt-driven
and regex-scored, per the CoT plan).

Also pass ``--async-loop.training-batch-builder.training-sample-builder.no-drop-zero-std-reward-groups``
on the CLI so all-zero-reward cold-start groups still assemble a batch.
"""

from __future__ import annotations

import torch

from renderers import DefaultRendererConfig

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper

from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.components.renderer import from_renderers
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.ezpz.optimizer.containers import default_adamw
from torchtitan.experiments.ezpz.rl.actors.ezpz_generator import xpu_vllm_engine_config
from torchtitan.experiments.ezpz.rl.model_configs import (
    agpt_rl_model_configs,
    AGPT_RL_PRECISION,
    disable_flex_max_autotune,
)
from torchtitan.experiments.ezpz.rl.reason_agpt.data import GSM8KReasonDataset
from torchtitan.experiments.ezpz.rl.reason_agpt.env import GSM8KReasonEnv
from torchtitan.experiments.ezpz.rl.reason_agpt.reward import (
    AnswerCloseReward,
    AnswerCorrectReward,
    AnswerExtractableReward,
    ThinkFormatReward,
)
from torchtitan.experiments.ezpz.rl.reason_agpt.rollouter import (
    GSM8KReasonRollouter,
    GSM8KReasonWorker,
)
from torchtitan.experiments.ezpz.rl.renderer import ExtraStopTokensRendererConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.transport.model_state_dict import ModelStateDictTransport
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.data import IterableRolloutDataLoader
from torchtitan.rl.rollout.rubric import Rubric
from torchtitan.rl.rollout.token_env import TokenEnv
from torchtitan.rl.trainer.losses import GRPOLoss
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder


def _gsm8k_rollouter(
    *, max_steps: int, num_samples: int = 0
) -> GSM8KReasonRollouter.Config:
    """Upstream-style rollouter with: our one-shot CoT env, the four-component
    dense reward, GRPO std-normalized advantage, and the given difficulty band."""
    return GSM8KReasonRollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=GSM8KReasonDataset.Config(
                seed=42, split="train", max_steps=max_steps, num_samples=num_samples
            )
        ),
        validation_dataset=GSM8KReasonDataset.Config(
            seed=99, split="test", max_steps=0, shuffle=False
        ),
        worker=GSM8KReasonWorker.Config(
            rubric=Rubric.Config(
                reward_fns=[
                    ThinkFormatReward.Config(weight=0.20),
                    AnswerExtractableReward.Config(weight=0.05),
                    AnswerCloseReward.Config(weight=0.20),
                    AnswerCorrectReward.Config(weight=0.55),
                ],
            ),
            message_env=GSM8KReasonEnv.Config(),
            token_env=TokenEnv.Config(max_rollout_tokens=2048, max_num_turns=1),
            advantage=AdvantageEstimator.Config(should_std_normalize=True),
        ),
    )


def _agpt_grpo_config(
    *,
    num_training_steps: int,
    num_groups_per_train_step: int,
    group_size: int,
    max_steps: int,
    lr: float,
    lora_rank: int = 8,
    clip_eps: float = 0.2,
    ckpt_interval: int = 20,
    max_tokens: int = 700,
    num_samples: int = 0,
) -> Controller.Config:
    # Disable FlexInnerAttention max_autotune on XPU (backward autotuning exceeds XPU
    # register limits -> OUT_OF_RESOURCES). Matches the working alphabet_sort_agpt run.
    disable_flex_max_autotune()
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=1, tensor_parallel_degree=1
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1, tensor_parallel_degree=1
    )
    trainer_model, generator_model = agpt_rl_model_configs(
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
        lora_rank=lora_rank,
        lora_alpha=2.0 * lora_rank,
    )
    # Before #5779 the RL trainer packed at training.max_context_length=2048
    # while the generator served the flavor's own length; keep both.
    trainer_model.max_context_length = 2048
    # torch.distributed._transport only ships a backend for NIXL/Mooncake, and
    # neither builds for XPU. On XPU take TorchStore instead (what the ezpz
    # launcher steers to anyway via TORCHSTORE_TRANSPORT); CUDA keeps the NIXL default.
    model_state_dict_transport = (
        None if torch.xpu.is_available() else ModelStateDictTransport.Config()
    )
    return Controller.Config(
        model_state_dict_transport=model_state_dict_transport,
        # fp32 master weights AND fp32 generation; see AGPT_RL_PRECISION.
        precision=AGPT_RL_PRECISION,
        # Overridden on the CLI with --hf_assets_path=<staged Stage-1 ckpt dir>.
        # Default points at the Stage-1 cold-start CoT-SFT checkpoint (cot.md).
        hf_assets_path="outputs/sft/agpt2b-gsm8k-r1cot-8n/checkpoint-16-hf",
        async_loop=AsyncLoopConfig(
            num_training_steps=num_training_steps,
            num_prompts_per_train_step=num_groups_per_train_step,
            num_samples_per_prompt=group_size,
            # Validate before and after training, as before the upstream sync
            # (validate_after_training now defaults to False).
            validation=ValidationConfig(steps=20, validate_after_training=True),
            # Moved under async_loop.training_batch_builder upstream.
            training_batch_builder=TrainingBatchBuilder.Config(
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False
                ),
            ),
        ),
        rollouter=_gsm8k_rollouter(max_steps=max_steps, num_samples=num_samples),
        # AuroraGPT uses the original Gemma chat template with
        # <start_of_turn>/<end_of_turn>. Use the checkpoint's own Jinja template;
        # reasoning remains prompt-driven and regex-scored.
        # DefaultRendererConfig does not infer AuroraGPT's <end_of_turn> token
        # from this tokenizer. Add the exact AGPT EOS/turn-boundary IDs so vLLM
        # returns one completed response instead of repeating answer blocks until
        # max_tokens, which the rollout layer classifies as truncated and scores 0.
        renderer=ExtraStopTokensRendererConfig(
            renderer=from_renderers(DefaultRendererConfig()),
            extra_stop_token_ids=(1, 107),
        ),
        # No metric loggers (was enable_wandb=False before #5775).
        metrics=MetricsProcessor.Config(),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=default_adamw(lr=lr),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=2, decay_type="linear"
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                num_tokens_per_microbatch_per_dp_rank=2 * 2048,
            ),
            parallelism=trainer_parallelism,
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True,
                interval=ckpt_interval,
                last_save_model_only=False,
            ),
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    clip_eps=clip_eps,
                    global_vocab_size=decoder_vocab_size(trainer_model),
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            # fp32 generation -- THE fix for coherent agpt-2b output on XPU -- now
            # comes from precision.param_dtype (the generator mirrors it, #5776).
            gpu_memory_limit=0.70,
            # vLLM engine in eager mode (no CUDA-graph capture on XPU).
            engine=xpu_vllm_engine_config(),
            parallelism=generator_parallelism,
            # agpt_rl_model_configs always applies LoRA, which freezes the base. Since
            # upstream #5844 weight syncs carry only the trainable adapters, so the
            # generator loads the frozen base from the same HF checkpoint as the trainer.
            checkpointer=CheckpointManager.Config(initial_load_in_hf=True),
            # max_tokens raised well above the alphabet_sort default so a full CoT
            # (<think> reasoning + <answer>) is not truncated to zero reward.
            # top_p was 0.95; SamplingConfig now rejects top_p < 1 because the
            # trainer computes logprobs over the full vocabulary (upstream #5317).
            sampling=SamplingConfig(temperature=0.8, max_tokens=max_tokens),
        ),
    )


def rl_grpo_lora_agpt_2b_gsm8k() -> Controller.Config:
    """Default agpt-2b GSM8K CoT GRPO+LoRA smoke (short run, full difficulty).

    Also pass ``--async-loop.training-batch-builder.training-sample-builder.no-drop-zero-std-reward-groups``
    on the CLI so all-zero-reward cold-start groups still assemble a batch.
    """
    return _agpt_grpo_config(
        num_training_steps=3,
        num_groups_per_train_step=4,
        group_size=4,
        max_steps=0,
        lr=2e-6,
    )


def rl_grpo_lora_agpt_2b_gsm8k_long() -> Controller.Config:
    """Longer easy-subset run (400 steps) -- same validated config as the _easy
    smoke that trained clean to 100 steps (reward 0.118 -> 0.217), just 4x the
    steps to see how far CoT accuracy climbs. group_size=4, easy curriculum."""
    return _agpt_grpo_config(
        num_training_steps=400,
        num_groups_per_train_step=8,
        group_size=4,
        max_steps=3,
        lr=2e-5,
    )


def rl_grpo_lora_agpt_2b_gsm8k_easy() -> Controller.Config:
    """Easy-subset variant (<=3 calculator steps) + lr 2e-5 -- the CoT-plan
    recommendation: a difficulty band where more groups start MIXED so GRPO has a
    dense gradient. group_size=4 (num_generations 4)."""
    return _agpt_grpo_config(
        num_training_steps=100,
        num_groups_per_train_step=8,
        group_size=4,
        max_steps=3,
        lr=2e-5,
    )


def rl_grpo_lora_agpt_2b_gsm8k_b2long() -> Controller.Config:
    """Longer B2 run (100 steps) -- the smoke's proven-safe recipe scaled up.

    Same knobs as rl_grpo_lora_agpt_2b_gsm8k_b2smoke (lr=2e-6, easy curriculum,
    group_size=4) which lifted held-out validation reward 0.382 -> 0.425 and
    ThinkFormat 0.950 -> 1.000 over 20 steps with NO envelope decay. Deliberately
    keeps lr=2e-6 (not the hotter _easy/_long default 2e-5) for an UNATTENDED run:
    GRPOLoss has no KL anchor, so the base prior holding format is the only
    restoring force -- a conservative lr keeps it. ckpt every 25 so a walltime
    kill still leaves resumable + evaluatable checkpoints. Guardrail: format must
    stay >= 0.9; re-eval a real merged checkpoint on the shared 200-problem GSM8K
    metric, do not trust the reward curve."""
    return _agpt_grpo_config(
        num_training_steps=100,
        num_groups_per_train_step=8,
        group_size=4,
        max_steps=3,
        lr=2e-6,
        ckpt_interval=25,
    )


def rl_grpo_lora_agpt_2b_gsm8k_b2smoke() -> Controller.Config:
    """B2 pre-flight smoke on the STRONG cold-start base (checkpoint-93-hf,
    format 0.985, acc 0.205). Audit-recommended SAFE settings for a base we do
    NOT want to destabilize: easy curriculum (more MIXED groups -> dense
    gradient), lr=2e-6 (10x below the _easy default 2e-5, which was validated
    only on the old weak base and has no KL anchor to fall back on), 20 training
    steps, ckpt every 10 (so a walltime kill still leaves a resumable ckpt --
    the launcher wraps python in `timeout`, and last-step force-save only fires
    on clean completion). Pass CKPT=<checkpoint-93-hf> on the CLI. Success =
    mean reward rises AND format_hit_rate stays >= 0.9 (the hard tripwire: with
    only clip_eps and no KL/ref anchor, the B2 base prior holding the envelope
    is the sole restoring force)."""
    return _agpt_grpo_config(
        num_training_steps=20,
        num_groups_per_train_step=8,
        group_size=4,
        max_steps=3,
        lr=2e-6,
        ckpt_interval=10,
    )
