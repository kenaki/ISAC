#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright 2026 Interlat Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Interlat Core Training Module

Main training script for Interlat models with hidden state integration.
"""

from dataclasses import dataclass, field
import json
import math
import pathlib
from typing import Dict, Optional, Sequence, Tuple, Union, List
import os
import pandas as pd
import torch
import numpy as np
import re
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
import transformers
from transformers import Trainer, TrainerCallback
from transformers import EarlyStoppingCallback
from transformers.trainer_pt_utils import LabelSmoother
from transformers.trainer_utils import IntervalStrategy
import matplotlib.pyplot as plt
import torch.distributed as dist
from contextlib import suppress

import random
import time
from tqdm import tqdm
import string

import pyarrow as pa
import datasets

try:
    from .fastchat.conversation import SeparatorStyle
    from .fastchat.model.model_adapter import get_conversation_template, get_model_adapter
    from .arguments import ModelArguments, DataArguments, TrainingArguments
    from .callbacks import (
        OptimizerDebugCallback,
        ParameterChangeCallback,
        SaveMHAStateCallback,
        EvalReportCallback,
        GradientLoggingCallback,
        LossRecorderCallback,
    )
    from .hidden_model.custom_model import ModelWithInsertedHiddenState
    from .data_processor import make_supervised_data_module
except ImportError:
    from fastchat.conversation import SeparatorStyle
    from fastchat.model.model_adapter import get_conversation_template, get_model_adapter
    from arguments import ModelArguments, DataArguments, TrainingArguments
    from callbacks import (
        OptimizerDebugCallback,
        ParameterChangeCallback,
        SaveMHAStateCallback,
        EvalReportCallback,
        GradientLoggingCallback,
        LossRecorderCallback,
    )
    from hidden_model.custom_model import ModelWithInsertedHiddenState
    from data_processor import make_supervised_data_module

# Optional: if you have a Hugging Face token, you can set it here (not required)
# os.environ["HF_TOKEN"] = "your_hf_token_here"

IGNORE_TOKEN_ID = LabelSmoother.ignore_index
IGNORE = -100
EPS = 1e-8  # Prevent log(0)

seed_value = 42
np.random.seed(seed_value)
random.seed(seed_value)
os.environ['PYTHONHASHSEED'] = str(seed_value)

torch.manual_seed(seed_value)
torch.cuda.manual_seed(seed_value)
torch.cuda.manual_seed_all(seed_value)

def detect_precision() -> str:
    """
    Automatically detect the best supported precision on the current device.
    Returns: "bf16", "fp16", or "no"
    """
    if not torch.cuda.is_available():
        print("CUDA not available, using CPU mode, mixed precision disabled")
        return "no"

    device = torch.cuda.get_device_properties(0)

    if device.major >= 8:
        print(f"GPU {device.name} supports bfloat16, using bf16 mixed precision")
        return "bf16"
    elif device.supports_fp16:
        print(f"GPU {device.name} supports float16, using fp16 mixed precision")
        return "fp16"
    else:
        print(f"GPU {device.name} does not support mixed precision, using default precision")
        return "no"


class StopAtStepCallback(TrainerCallback):
    """ISAC: end training after a given optimizer step without shortening the LR schedule.
    The checkpoint and eval due at that step still run (the Trainer checks the flag after them)."""

    def __init__(self, stop_at_step):
        self.stop_at_step = int(stop_at_step)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_at_step:
            control.should_training_stop = True
        return control


class GradientSafeWrapper(nn.Module):
    """Gradient-safe wrapper to prevent gradient explosion"""

    def __init__(self, module, max_grad=1.0):
        super().__init__()
        self.module = module
        self.max_grad = max_grad

    def forward(self, x):
        out = self.module(x)
        if self.training:
            out.register_hook(lambda grad: torch.clamp(grad, -self.max_grad, self.max_grad))
        return out


local_rank = None

def rank0_print(*args):
    if local_rank == 0:
        print(*args)

def trainer_save_model_safe(trainer: transformers.Trainer):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType, FullStateDictConfig

    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(
            trainer.model, StateDictType.FULL_STATE_DICT, save_policy
    ):
        trainer.save_model()

# ISAC (Spark): DeepSpeed's ZeRO optimizer asks NVML for the free GPU memory, and the GB10's unified memory
# answers NVMLError_NotSupported. Use torch's own query instead; the value only decides whether ZeRO flattens
# a parameter group on the GPU or stages it through the CPU first.
try:
    from deepspeed.accelerator.cuda_accelerator import CUDA_Accelerator as _DSCudaAccelerator

    def _available_memory_via_torch(self, device_index=None):
        return torch.cuda.mem_get_info(device_index)[0]

    _DSCudaAccelerator.available_memory = _available_memory_via_torch
except ImportError:
    pass


def train():
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = getattr(training_args, "local_rank", -1)
    if local_rank in (-1, 0):
        print("[Before overrides]")
        print("save_total_limit =", training_args.save_total_limit, flush=True)
        print("save_steps       =", training_args.save_steps, flush=True)
        print("load_best_model_at_end =", training_args.load_best_model_at_end, flush=True)

    training_args.evaluation_strategy = IntervalStrategy.STEPS
    training_args.save_strategy = IntervalStrategy.STEPS
    training_args.load_best_model_at_end = False
    local_rank = training_args.local_rank

    if local_rank in (-1, 0):
        print("[After overrides]")
        print("save_total_limit =", training_args.save_total_limit, flush=True)
        print("save_steps       =", training_args.save_steps, flush=True)
        print("load_best_model_at_end =", training_args.load_best_model_at_end, flush=True)

    training_args.max_grad_norm = 3
    print(f"Output_dir: {training_args.output_dir}")

    # Initialize loss callback
    loss_recorder = LossRecorderCallback(
        log_path=os.path.join(training_args.output_dir, "loss_log.csv"),
        plot_path=os.path.join(training_args.output_dir, "loss_curve.png")
    )

    # Automatically detect precision
    precision_mode = detect_precision()
    if precision_mode == "bf16":
        training_args.bf16 = True
        training_args.fp16 = False
    elif precision_mode == "fp16":
        training_args.fp16 = True
        training_args.bf16 = False
    else:
        training_args.fp16 = False
        training_args.bf16 = False

    model_path = model_args.model_name_or_path
    print(f'model_path: {model_path}')

    print("Loading model from Hugging Face or local path...")
    model_args.model_name_or_path = model_path
    print(f"Model_path: {model_args.model_name_or_path}")

    # Set RoPE scaling factor
    config = transformers.AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        trust_remote_code=model_args.trust_remote_code,
    )
    orig_ctx_len = getattr(config, "max_position_embeddings", None)
    if orig_ctx_len and training_args.model_max_length > orig_ctx_len:
        scaling_factor = float(math.ceil(training_args.model_max_length / orig_ctx_len))
        config.rope_scaling = {"type": "linear", "factor": scaling_factor}
    config.use_cache = False

    # Load base model
    rank0_print(f"Loading model from {model_args.model_name_or_path}")
    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=training_args.cache_dir,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation="sdpa",  # ISAC: no FlashAttention-2 build for this GPU (sm_121); same math
        torch_dtype=torch.bfloat16
    )

    #####this part is added - Freeze pretrained actor weights
    for param in base_model.parameters():
        param.requires_grad = False

    print("Frozen all pretrained actor parameters")
    ########

    ## this part is added
    # base_model.gradient_checkpointing_enable()
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    base_model.config.use_cache = False

    # 🔧 Safe dtype conversion
    def safe_to_bfloat16(model):
        print("🔧 [Safe Convert] Converting model to bfloat16...")
        converted_params = 0
        for name, module in model.named_modules():
            for param_name, param in list(module.named_parameters(recurse=False)):
                if param.dtype != torch.bfloat16:
                    new_param = torch.nn.Parameter(
                        param.data.to(torch.bfloat16),
                        requires_grad=param.requires_grad
                    )
                    setattr(module, param_name, new_param)
                    converted_params += 1
                    if converted_params <= 5:
                        print(f"  🔧 Converted param: {name}.{param_name}")
        for buffer in model.buffers():
            if buffer.dtype != torch.bfloat16:
                buffer.data = buffer.data.to(torch.bfloat16)
        print(f"🔧 [Safe Convert] Converted {converted_params} parameters to bfloat16")

    safe_to_bfloat16(base_model)

    # Create model with prepended hidden states if needed
    use_position_tracking = model_args.prepended_length > 0 and model_args.prepend_position == "first_human"

    if model_args.prepended_length > 0:
        hidden_size = base_model.config.hidden_size
        model_args.prepended_learnable = False

        model = ModelWithInsertedHiddenState(
            base_model,
            model_args.prepended_length,
            hidden_size,
            prepended_learnable=model_args.prepended_learnable,
            plan_similarity_weight=model_args.plan_similarity_weight,
            random_contrast_weight=model_args.random_contrast_weight,
            prepended_input_dim=hidden_size,
            baseline_mode=model_args.baseline_mode,
            pure_channel_prob=model_args.pure_channel_prob,
            pure_text_prob=model_args.pure_text_prob,
            pure_latent_prob=model_args.pure_latent_prob,
            sep_mode=model_args.sep_mode,
            sep_margin=model_args.sep_margin,
            sep_weight=model_args.sep_weight,
        )
        rank0_print(f"ISAC pure_channel_prob: {model_args.pure_channel_prob}")
        rank0_print(f"ISAC slot shares: all_text={model.pure_text_prob} all_latent={model.pure_latent_prob}")
        rank0_print(f"ISAC sep_mode: {model.sep_mode} margin={model.sep_margin} weight={model.sep_weight}")
        rank0_print(f"ISAC baseline_mode: {model_args.baseline_mode}")
        rank0_print(f"Created model with {model_args.prepended_length} prepended hidden states")
        rank0_print(f"Prepended states learnable: {model_args.prepended_learnable}")
        rank0_print(f"Prepend position: {model_args.prepend_position}")
        rank0_print("Using hidden states from dataset, not random initialization")
    else:
        model = base_model

    ############# this part added
    # Check which parameters will be trained
    base_trainable = sum(
        p.numel() for p in model.base_model.parameters() if p.requires_grad
    )
    adapter_trainable = sum(
        p.numel() for name, p in model.named_parameters()
        if not name.startswith("base_model.") and p.requires_grad
    )

    print(f"Base model trainable parameters: {base_trainable:,}")
    print(f"Adapter trainable parameters: {adapter_trainable:,}")
    ############

    ########### this part added 
    # Save initial ISAC adapter weights before training
    if hasattr(model, "hidden_mha"):

        os.makedirs(training_args.output_dir, exist_ok=True)

        initial_adapter_state = {
            "hidden_mha": {
                k: v.detach().cpu().clone()
                for k, v in model.hidden_mha.state_dict().items()
            },
            "pre_ln": {
                k: v.detach().cpu().clone()
                for k, v in model.pre_ln.state_dict().items()
            },
            "post_ln": {
                k: v.detach().cpu().clone()
                for k, v in model.post_ln.state_dict().items()
            },
            "adaptive_proj": {
                k: v.detach().cpu().clone()
                for k, v in model.adaptive_proj.state_dict().items()
            },
            "scale": model.scale.detach().cpu().clone(),
            "output_scale": model.output_scale.detach().cpu().clone(),
        }

        initial_path = os.path.join(
            training_args.output_dir,
            "initial_hidden_mha_state.pt"
        )
        torch.save(initial_adapter_state, initial_path)
        print(f"[INITIAL ADAPTER SAVED] {initial_path}")
        ################

    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side=model_args.padding_side,
        use_fast=False,
        trust_remote_code=model_args.trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if tokenizer.pad_token != tokenizer.unk_token and tokenizer.unk_token is not None:
        tokenizer.pad_token = tokenizer.unk_token
    else:
        tokenizer.unk_token = tokenizer.pad_token

    print(f"use_position_tracking is: {use_position_tracking}")

    # Add special tokens
    if use_position_tracking:
        special_tokens_dict = {'additional_special_tokens': ['<FIRST_HUMAN_END>', '<bop>', '<eop>']}
        num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)
        if num_added_toks > 0:
            model.resize_token_embeddings(len(tokenizer))

    # Load data
    data_module = make_supervised_data_module(
        tokenizer=tokenizer,
        data_args=data_args,
        model_path=model_args.model_name_or_path,
        use_position_tracking=use_position_tracking,
        prepended_length=model_args.prepended_length
    )

    # Safely move model to device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    def safe_to_device(model, device):
        print(f"🔧 [Safe Move] Moving model to device {device}...")
        moved_params = 0
        for name, module in model.named_modules():
            for param_name, param in list(module.named_parameters(recurse=False)):
                if param.device != device:
                    new_param = torch.nn.Parameter(
                        param.data.to(device),
                        requires_grad=param.requires_grad
                    )
                    setattr(module, param_name, new_param)
                    moved_params += 1
                    if moved_params <= 5:
                        print(f"  🔧 Moved param: {name}.{param_name}")
        for module in model.modules():
            for name, buffer in list(module.named_buffers(recurse=False)):
                if buffer is not None and buffer.device != device:
                    module.register_buffer(name, buffer.to(device))
        print(f"🔧 [Safe Move] Moved {moved_params} parameters to {device}")

    safe_to_device(model, device)

    #this is added 
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(
        f"Trainable percentage: "
        f"{100 * trainable_params / total_params:.2f}%"
    )
    #

    tokenizer.padding_side = "right"
    model.tokenizer = tokenizer

    training_args.save_safetensors = False
    training_args.remove_unused_columns = False
    training_args.per_device_train_batch_size = 1

    # Disable wandb by default; users can override via --report_to
    if not hasattr(training_args, 'report_to') or training_args.report_to == ['none']:
        training_args.report_to = []

    print("🔧 Safely converting model to bfloat16...")
    safe_to_bfloat16(model)
    print("✅ Model dtype conversion completed, parameter types preserved")

    # Ensure eval_strategy is consistent with evaluation_strategy
    training_args.evaluation_strategy = "steps"
    training_args.save_strategy = "steps"
    setattr(training_args, "eval_strategy", training_args.evaluation_strategy)
    print("evaluation_strategy =", training_args.evaluation_strategy)
    print("eval_strategy =", getattr(training_args, "eval_strategy", None))
    print("save_strategy =", training_args.save_strategy)
    print("eval_steps    =", training_args.eval_steps)
    print("save_steps    =", training_args.save_steps)

    # Start trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        **data_module,
        callbacks=[
            loss_recorder,
            EvalReportCallback(
                tokenizer=tokenizer,
                eval_dataset=data_module["eval_dataset"],
                data_collator=data_module["data_collator"],
                num_samples=3,
            ),
            OptimizerDebugCallback(),
            SaveMHAStateCallback(),
            GradientLoggingCallback(),
            ParameterChangeCallback(model_reference=model),
        ] + ([StopAtStepCallback(model_args.stop_at_step)] if model_args.stop_at_step > 0 else []),
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)  # ISAC: let a long run resume

    # Final fix for lm_head (if needed)
    model.base_model.lm_head.weight = torch.nn.Parameter(model.base_model.lm_head.weight.clone())

    # Save model
    model.config.use_cache = True
    trainer.save_state()
    trainer.save_model(training_args.output_dir)
    model.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train()
