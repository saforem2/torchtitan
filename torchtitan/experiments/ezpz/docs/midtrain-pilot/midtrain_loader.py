# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from torchtitan.components.data.loader import BaseDataLoader, GrainDataLoader
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.checkpointer.base import DATALOADER
from torchtitan.experiments.ezpz.grain_checkpoint import GrainStreamingCheckpointManager

logger = logging.getLogger(__name__)


def reasoning_fraction(microbatch_index, *, microbatches_per_step, ramp_steps, final_fraction):
    step = microbatch_index // microbatches_per_step + 1
    return final_fraction * min(step / ramp_steps, 1.0)


def replace_prefix(batch, *, input_ids, labels, input_length, eos_id):
    if not 1 < input_length < batch.input.numel():
        raise ValueError('Reasoning prefix must contain EOS and leave a base-token tail')
    if not bool((batch.labels != -100).all()):
        raise ValueError('Matched base microbatch must contain only loss-bearing tokens')
    source = torch.tensor(input_ids[:input_length], dtype=torch.int64)
    targets = torch.tensor(labels[:input_length - 1], dtype=torch.int64)
    if not torch.equal(source[1:], targets):
        raise ValueError('Reasoning labels are not next-token aligned')
    if int(source[-1]) != eos_id:
        raise ValueError('Complete reasoning prefix must end with the tokenizer EOS')
    # The prefix ends in EOS; its next-token target is the retained base tail.
    boundary_target = batch.input[input_length].item()
    batch.input[:input_length].copy_(source)
    batch.labels[:input_length - 1].copy_(targets)
    batch.labels[input_length - 1] = boundary_target
    indices = torch.arange(batch.input.numel())
    starts = torch.where(batch.positions == 0, indices, 0)
    starts[:input_length] = 0
    starts[1:input_length] = torch.where(
        batch.input[:input_length - 1] == eos_id, indices[1:input_length], 0,
    )
    starts[input_length] = input_length
    batch.positions.copy_(indices - starts.cummax(0).values)
    return input_length, input_length - 1


class MidtrainingDataLoader(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        base: GrainDataLoader.Config
        corpus: str
        base_step: int
        microbatches_per_step: int
        output_dir: str
        final_fraction: float = 0.0
        ramp_steps: int = 10
        eos_id: int = 100257

        def __post_init__(self):
            BaseDataLoader.Config.__post_init__(self)
            if not 0 <= self.final_fraction <= 0.02:
                raise ValueError('This campaign supports only control or a fraction up to 2%')
            if self.ramp_steps <= 0 or self.microbatches_per_step <= 0:
                raise ValueError('Ramp and microbatches per step must be positive')

    def __init__(self, config, *, dp_world_size, dp_rank, tokenizer,
                 max_context_length, num_tokens_per_microbatch, **kwargs):
        if max_context_length != 4096 or num_tokens_per_microbatch != 4096:
            raise ValueError('Matched campaign requires one 4096-token row per microbatch')
        self.config = config
        self.base = config.base.build(
            dp_world_size=dp_world_size, dp_rank=dp_rank, tokenizer=tokenizer,
            max_context_length=max_context_length,
            num_tokens_per_microbatch=num_tokens_per_microbatch, **kwargs,
        )
        self.rank = dp_rank
        self.world_size = dp_world_size
        self.max_num_documents = config.max_num_documents
        self.cursor = 0
        self.debt = 0.0
        self.reason_rows = 0
        self.reason_input_tokens = 0
        self.reason_target_tokens = 0
        self.total_tokens = 0
        self.inputs = self.targets = self.lengths = None
        if config.final_fraction:
            directory = Path(config.corpus)
            self.inputs = np.load(directory / 'input_ids.npy', mmap_mode='r')
            self.targets = np.load(directory / 'labels.npy', mmap_mode='r')
            self.lengths = np.load(directory / 'input_lengths.npy', mmap_mode='r')
            if self.inputs.shape != self.targets.shape or self.inputs.shape[1] != 4096:
                raise ValueError('Reasoning arrays must contain matching 4096-token rows')
            if len(self.lengths) != len(self.inputs) or not len(self.inputs):
                raise ValueError('Reasoning corpus is empty or has inconsistent lengths')
            if not bool(((self.lengths > 1) & (self.lengths < 4096)).all()):
                raise ValueError('Reasoning rows must retain a base-token tail')
            self.row_stride = max(1, int(len(self.inputs) * 0.6180339887498949))
            while math.gcd(self.row_stride, len(self.inputs)) != 1:
                self.row_stride += 1
        output = Path(config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.exposure_path = output / f'exposure-rank-{dp_rank}.jsonl'
        self.stream = self.exposure_path.open('a')
        self.before_step = (0, 0, 0)
        logger.info('MIDTRAIN_LOADER rank=%s base_step=%s fraction=%s microbatches_per_step=%s',
                    dp_rank, config.base_step, config.final_fraction, config.microbatches_per_step)

    def __iter__(self):
        for batch in self.base:
            if not isinstance(batch, TokenizedTrainingMicrobatch):
                raise TypeError('Midtraining overlay requires the standard tokenized Grain microbatch')
            rate = reasoning_fraction(
                self.cursor, microbatches_per_step=self.config.microbatches_per_step,
                ramp_steps=self.config.ramp_steps, final_fraction=self.config.final_fraction,
            )
            self.debt += rate * batch.input.numel()
            if self.config.final_fraction:
                row = ((self.rank + self.world_size * self.reason_rows) * self.row_stride) % len(self.inputs)
                size = int(self.lengths[row])
                if self.debt >= size:
                    input_tokens, target_tokens = replace_prefix(
                        batch, input_ids=self.inputs[row], labels=self.targets[row], input_length=size,
                        eos_id=self.config.eos_id,
                    )
                    self.debt -= input_tokens
                    self.reason_rows += 1
                    self.reason_input_tokens += input_tokens
                    self.reason_target_tokens += target_tokens
            self.cursor += 1
            self.total_tokens += batch.input.numel()
            if self.cursor % self.config.microbatches_per_step == 0:
                previous_inputs, previous_targets, previous_total = self.before_step
                inputs = self.reason_input_tokens - previous_inputs
                targets = self.reason_target_tokens - previous_targets
                total = self.total_tokens - previous_total
                row = {
                    'step': self.config.base_step + self.cursor // self.config.microbatches_per_step,
                    'rank': self.rank, 'requested_fraction': rate,
                    'reasoning_input_tokens': inputs, 'reasoning_target_tokens': targets,
                    'loss_bearing_tokens': total, 'realized_input_fraction': inputs / total,
                    'realized_target_fraction': targets / total, 'deferred_input_token_debt': self.debt,
                }
                self.stream.write(json.dumps(row) + '\n')
                self.stream.flush()
                self.before_step = (self.reason_input_tokens, self.reason_target_tokens, self.total_tokens)
                if self.rank == 0:
                    logger.info('MIDTRAIN_EXPOSURE %s', json.dumps(row))
            yield batch

    def state_dict(self):
        return {
            'version': 1, 'world_size': self.world_size, 'base': self.base.state_dict(),
            f'dp_rank_{self.rank}': {
                'cursor': self.cursor, 'debt': self.debt, 'reason_rows': self.reason_rows,
                'reason_input_tokens': self.reason_input_tokens,
                'reason_target_tokens': self.reason_target_tokens, 'total_tokens': self.total_tokens,
                'before_step': self.before_step,
            },
        }

    def load_state_dict(self, state_dict):
        if state_dict['version'] != 1 or state_dict['world_size'] != self.world_size:
            raise ValueError('Midtraining loader version or data-parallel degree changed')
        rank_state = state_dict[f'dp_rank_{self.rank}']
        self.base.load_state_dict(state_dict['base'])
        for key in ('cursor', 'debt', 'reason_rows', 'reason_input_tokens', 'reason_target_tokens', 'total_tokens'):
            setattr(self, key, rank_state[key])
        self.before_step = tuple(rank_state['before_step'])

    def close(self):
        self.base.close()
        self.stream.close()


class MidtrainingCheckpointManager(GrainStreamingCheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(GrainStreamingCheckpointManager.Config):
        seed_checkpoint: str

    def __init__(self, config, **kwargs):
        self.seed_checkpoint = config.seed_checkpoint
        super().__init__(config, **kwargs)

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf, from_quantized):
        if str(Path(checkpoint_id).resolve()) == str(Path(self.seed_checkpoint).resolve()):
            if from_hf or from_quantized:
                raise ValueError('Matched initialization requires a full native training checkpoint')
            states = {key: value for key, value in states.items() if key != DATALOADER}
            logger.info('MIDTRAIN_SEED_LOAD full model/optimizer/LR/train state; reset only incompatible 6144-rank dataloader')
        super()._load_checkpoint(states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized)
