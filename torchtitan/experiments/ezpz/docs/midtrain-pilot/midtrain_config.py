# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from torchtitan.experiments.ezpz.agpt.config_registry import agpt_v2_4b_4k_olmo_mix
from torchtitan.experiments.ezpz.optimizer.containers import default_adamw
from torchtitan.experiments.ezpz.trainer import FaultTolerantTrainer

from midtrain_loader import MidtrainingCheckpointManager, MidtrainingDataLoader

ROOT = Path('/home/foremans/midtrain-4b-20261206')
TOKENIZER = '/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-v2-olmomix-e106d3aac/assets/hf/OLMo-2-1124-7B'
logger = logging.getLogger(__name__)


def local_tensor(tensor):
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


class MidtrainingTrainer(FaultTolerantTrainer):
    @dataclass(kw_only=True, slots=True)
    class Config(FaultTolerantTrainer.Config):
        health_path: str
        seed_step: int

    def _train_step(self, data_iterator):
        engine = self.engine
        step = engine.num_completed_steps + 1
        if not getattr(self, '_loaded_state_checked', False):
            parameters = [value for part in engine.model_parts for value in part.parameters()]
            optimizer_states = [optimizer.state[value] for optimizer in engine.optim.optimizers
                                for value in parameters if value in optimizer.state]
            if len(parameters) != 243 or len(optimizer_states) != 243:
                raise RuntimeError('Matched fork did not restore all 243 AdamW parameter states')
            steps = torch.stack([local_tensor(state['step']).reshape(()) for state in optimizer_states])
            if not bool((steps == step - 1).all()):
                raise RuntimeError('Restored AdamW update counters disagree with the checkpoint step')
            if engine.optim.lr_schedulers.state_dict()['last_epoch'] != step - 1:
                raise RuntimeError('Restored LR scheduler step disagrees with optimizer state')
            for optimizer in engine.optim.optimizers:
                for group in optimizer.param_groups:
                    if (float(group['lr']), tuple(group['betas']), group['eps'], group['weight_decay'], group['fused']) != (1e-4, (0.9, 0.95), 1e-8, 0.1, True):
                        raise RuntimeError('Restored optimizer settings differ from the matched seed contract')
            if step == self.config.seed_step + 1 and engine.ntokens_seen != 229785600:
                raise RuntimeError('Frozen seed token counter was not restored')
            checks = [torch.isfinite(local_tensor(value)).all() for value in parameters]
            checks.extend(torch.isfinite(local_tensor(state[key])).all()
                          for state in optimizer_states for key in ('exp_avg', 'exp_avg_sq'))
            if not bool(torch.stack(checks).all()):
                raise RuntimeError('Frozen checkpoint contains nonfinite weights or AdamW moments')
            destination = Path(self.config.health_path)
            destination.mkdir(parents=True, exist_ok=True)
            rank = int(os.environ.get('RANK', '0'))
            record = {'rank': rank, 'step': step - 1, 'parameters': len(parameters),
                      'optimizer_states': len(optimizer_states), 'optimizer_step': step - 1,
                      'lr_scheduler_last_epoch': step - 1, 'ntokens_seen': engine.ntokens_seen,
                      'all_local_parameters_and_moments_finite': True, 'lr': 1e-4}
            with (destination / f'loaded-rank-{rank}.json').open('w') as stream:
                json.dump(record, stream)
            logger.info('MIDTRAIN_LOADED_STATE %s', json.dumps(record))
            self._loaded_state_checked = True
        name, parameter = next(
            (name, value) for part in engine.model_parts for name, value in part.named_parameters()
            if 'wqkv' in name or 'wq.weight' in name
        )
        local = local_tensor(parameter).detach().reshape(-1)
        before = local[:1024].clone()
        loss = super()._train_step(data_iterator)
        after = local_tensor(parameter).detach().reshape(-1)[:1024]
        if loss is None or not math.isfinite(loss) or not math.isfinite(engine._last_grad_norm) or not bool(torch.isfinite(after).all()) or torch.equal(before, after):
            raise RuntimeError(f'Midtraining step {step} did not produce a finite real parameter update')
        state = None
        for optimizer in engine.optim.optimizers:
            if parameter in optimizer.state:
                state = optimizer.state[parameter]
                break
        if state is None or 'exp_avg' not in state or 'exp_avg_sq' not in state:
            raise RuntimeError('Matched fork lost its AdamW moment state')
        optimizer_step = int(state['step'].item())
        if optimizer_step != step:
            raise RuntimeError(f'Optimizer update count {optimizer_step} differs from training step {step}')
        moment_checks = {}
        for key in ('exp_avg', 'exp_avg_sq'):
            moment = local_tensor(state[key]).detach().reshape(-1)[:1024]
            if not bool(torch.isfinite(moment).all()):
                raise RuntimeError(f'Nonfinite AdamW {key} at step {step}')
            moment_checks[key + '_sample_norm'] = float(moment.norm())
        maximum_update = float((after - before).abs().max())
        record = {'step': step, 'optimizer_step': optimizer_step, 'loss': loss,
                  'parameter': name, 'max_abs_update_sample': maximum_update,
                  'grad_norm': engine._last_grad_norm,
                  'new_arm_tokens': (engine.ntokens_seen - 229785600) * 96,
                  'lifetime_tokens': 1411802726400 + (engine.ntokens_seen - 229785600) * 96,
                  'parameter_sample_sha256': hashlib.sha256(after.cpu().numpy().tobytes()).hexdigest(),
                  **moment_checks}
        rank = int(os.environ.get('RANK', '0'))
        destination = Path(self.config.health_path)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / f'updates-rank-{rank}.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        if rank == 0:
            logger.info('MIDTRAIN_UPDATE %s', json.dumps(record))
        return loss


def configuration(arm):
    contract = json.loads((ROOT / 'contract.json').read_text())
    seed = Path(contract['seed_checkpoint'])
    if hashlib.sha256((seed / '.metadata').read_bytes()).hexdigest() != contract['seed_metadata_sha256']:
        raise ValueError('Frozen seed checkpoint metadata changed')
    if arm not in ('control', 'treatment'):
        raise ValueError('Unknown matched arm')
    cfg = agpt_v2_4b_4k_olmo_mix()
    cfg.hf_assets_path = TOKENIZER
    cfg.parallelism.data_parallel_shard_degree = 12
    cfg.parallelism.data_parallel_replicate_degree = 8
    cfg.parallelism.tensor_parallel_degree = 1
    cfg.parallelism.pipeline_parallel_degree = 1
    cfg.parallelism.context_parallel_degree = 1
    cfg.training.num_tokens_per_microbatch_per_dp_rank = 4096
    cfg.training.num_tokens_per_train_step = contract['tokens_per_update']
    cfg.training.steps = 56100 + int(os.environ.get('MIDTRAIN_ADDITIONAL_UPDATES', '40'))
    cfg.training.disable_accelerator_graphs = True
    cfg.optim.enable_accelerator_graph = False
    cfg.precision.dtype = 'float32'
    cfg.precision.param_dtype = 'bfloat16'
    cfg.precision.reduce_dtype = 'float32'
    cfg.optim.optimizer = default_adamw(lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True)
    cfg.optim.lr_scheduler.warmup_steps = 0
    cfg.optim.lr_scheduler.decay_ratio = 0.0
    cfg.optim.lr_scheduler.min_lr_factor = 1.0
    cfg.optim.lr_scheduler.total_steps = 56140
    cfg.debug.seed = 42
    cfg.validator = None
    cfg.metrics.log_freq = 1
    run = os.environ.get('MIDTRAIN_RUN', 'pilot')
    output = ROOT / arm / run
    cfg.dump_folder = str(output)
    cfg.dataloader = MidtrainingDataLoader.Config(
        base=cfg.dataloader, corpus=str(ROOT / 'data/reasoning-v1/train'),
        base_step=56100, microbatches_per_step=64, output_dir=str(output / 'exposure'),
        final_fraction=0.02 if arm == 'treatment' else 0.0, ramp_steps=10,
    )
    cfg.checkpointer = MidtrainingCheckpointManager.Config(
        **{field.name: getattr(cfg.checkpointer, field.name) for field in fields(cfg.checkpointer)},
        seed_checkpoint=str(seed),
    )
    cfg.checkpointer.initial_load_path = str(seed)
    cfg.checkpointer.initial_load_model_only = False
    cfg.checkpointer.initial_load_in_hf = False
    cfg.checkpointer.exclude_from_loading = []
    cfg.checkpointer.folder = str(output / 'checkpoints')
    cfg.checkpointer.interval = 10
    cfg.checkpointer.keep_latest_k = 0
    cfg.checkpointer.last_save_model_only = False
    cfg.checkpointer.last_save_in_hf = False
    cfg.checkpointer.async_mode = 'disabled'
    cfg.checkpointer.load_only = os.environ.get('MIDTRAIN_LOAD_ONLY') == '1'
    cfg.checkpoint = cfg.checkpointer
    cfg.comm.init_timeout_seconds = 3600
    cfg.comm.train_timeout_seconds = 3600
    cfg.nan_abort_consecutive = 1
    return MidtrainingTrainer.Config(
        **{field.name: getattr(cfg, field.name) for field in fields(cfg)},
        health_path=str(output / 'health'), seed_step=56100,
    )


def control():
    return configuration('control')


def treatment():
    return configuration('treatment')
