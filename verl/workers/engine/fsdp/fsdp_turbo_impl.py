# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

import logging
from contextlib import contextmanager
from dataclasses import replace

import torch

from verl.utils import tensordict_utils as tu
from verl.utils.fsdp_utils import fsdp2_load_full_state_dict

from ..base import EngineRegistry
from .transformer_impl import FSDPEngineWithLMHead

logger = logging.getLogger(__name__)


def _mtp_fsdp_plan(module, plan):
    """Keep shared parameters in a common FSDP unit when adding the actor's MTP units."""
    from fsdp_turbo.utils.str_match import module_name_match

    patterns = dict(plan.apply_modules or {})
    prefetch = None if plan.prefetch_modules is None else list(plan.prefetch_modules)
    for name in module.mtp_module_names:
        if name not in patterns:
            patterns[name] = {}
            if prefetch is not None:
                prefetch.append(name)

    owners = {}
    for name, param in module.named_parameters(remove_duplicate=False):
        owners.setdefault(id(param), []).append(name)
    shared = [names for names in owners.values() if len(names) > 1]
    if not shared:
        return replace(plan, apply_modules=patterns, prefetch_modules=prefetch)
    units = {}
    for name, _ in module.named_modules():
        # A child owning only one alias would replace it with a separate DTensor.
        prefix = name + "."
        if any(0 < sum(key.startswith(prefix) for key in aliases) < len(aliases) for aliases in shared):
            continue
        for pattern, options in patterns.items():
            if module_name_match(pattern, name):
                units.setdefault(name, {}).update(options)
    if prefetch is not None:
        prefetch = list(
            dict.fromkeys(name for pattern in prefetch for name in units if module_name_match(pattern, name))
        )
    return replace(plan, apply_modules=units, prefetch_modules=prefetch)


def _packed_mtp_targets(data, offsets, ignored_ids):
    """Align response supervision to each prediction depth before micro-batch splitting."""
    inputs, masks = data["input_ids"], data["loss_mask"]
    response_lengths = None
    if not masks.is_nested:
        attention = data.get("attention_mask")
        if attention is not None and not attention.is_nested:
            response_lengths = attention[:, -masks.size(1) :].sum(-1).tolist()
        elif "responses" in data and data["responses"].is_nested:
            response_lengths = data["responses"].offsets().diff().tolist()
        elif "prompts" in data and data["prompts"].is_nested:
            response_lengths = (inputs.offsets().diff() - data["prompts"].offsets().diff()).tolist()
        else:
            raise ValueError("Padded response masks require true response lengths for MTP")

    rows = []
    for i, (tokens, mask) in enumerate(zip(inputs.unbind(), masks.unbind(), strict=True)):
        if response_lengths is not None:
            mask = mask[: response_lengths[i]]
        if mask.numel() > tokens.numel():
            raise ValueError("MTP response length exceeds the sample length")
        labels = torch.full_like(tokens, -100)
        if mask.numel():
            response = tokens[-mask.numel() :]
            labels[-mask.numel() :] = response.masked_fill(~mask.bool(), -100)
        for token_id in ignored_ids:
            labels.masked_fill_(tokens == token_id, -100)
        row = tokens.new_full((tokens.numel(), len(offsets)), -100)
        for depth, shift in enumerate(offsets):
            row[:-shift, depth] = labels[shift:]
        rows.append(row)
    return torch.nested.nested_tensor_from_jagged(torch.cat(rows), offsets=inputs.offsets())


@EngineRegistry.register(model_type="language_model", backend="fsdp_turbo", device=["cuda", "npu"])
class FSDPTurboEngineWithLMHead(FSDPEngineWithLMHead):
    def _init_device_mesh(self):
        super()._init_device_mesh()
        self._init_parallel_state()

    def _init_parallel_state(self):
        from fsdp_turbo.distributed.parallel_state import get_parallel_state, init_parallel_state
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass

        self.fsdp_turbo_config = _dict_to_dataclass(FSDPTurboConfig, self.engine_config.turbo_config)
        self.fsdp_turbo_config.distributed.fsdp_plan.cpu_offload = self.engine_config.offload_policy
        init_parallel_state(self.fsdp_turbo_config)
        self._parallel_state = get_parallel_state()
        if self._is_ulysses_enabled():
            self._process_ulysses_config()

    def _load_language_model(self, **kwargs):
        mtp = self.model_config.mtp
        if not mtp.enable:
            return super()._load_language_model(**kwargs)

        from fsdp_turbo.models.utils import get_model_by_name

        arch = self.model_config.hf_config.model_type
        cls = get_model_by_name(f"{arch}_mtp") or get_model_by_name(arch)
        names = getattr(cls, "mtp_module_names", ())
        if not names:
            raise ValueError(f"{arch} has no registered FSDPTurbo MTP adapter with mtp_module_names")
        if mtp.enable_train and (
            self.use_ulysses_sp or not self.use_remove_padding or self.model_config.use_fused_kernels
        ):
            raise ValueError("FSDPTurbo MTP training requires packed inputs, SP=1 and the normal PPO forward")
        module, info = cls.from_pretrained(**kwargs, output_loading_info=True)
        self.mtp_target_offsets = tuple(module.mtp_target_offsets)
        if not self.mtp_target_offsets or any(offset <= 0 for offset in self.mtp_target_offsets):
            raise ValueError(f"{arch} must declare positive MTP prediction offsets")
        depth = len(self.mtp_target_offsets)
        self.mtp_loss_weights = tuple(getattr(module, "mtp_loss_weights", (1 / depth,) * depth))
        if len(self.mtp_loss_weights) != depth:
            raise ValueError(f"{arch} must declare one loss weight per MTP prediction depth")
        self.mtp_ignored_ids = tuple(getattr(module, "mtp_ignored_token_ids", ()))
        for name in names:
            child = module.get_submodule(name)
            if not any(True for _ in child.parameters()):
                raise ValueError(f"MTP module {name} has no checkpoint parameters")
            missing = [k for k in info["missing_keys"] if k.startswith(name + ".")]
            unexpected = [k for k in info["unexpected_keys"] if k.startswith(name + ".")]
            if missing or unexpected:
                raise ValueError(f"Invalid {arch} MTP checkpoint: missing={missing}, unexpected={unexpected}")
        if not mtp.enable_train:
            prefixes = tuple(name + "." for name in names)
            shared_with_backbone = {
                id(param)
                for key, param in module.named_parameters(remove_duplicate=False)
                if not key.startswith(prefixes)
            }
            for name in names:
                for param in module.get_submodule(name).parameters():
                    if id(param) not in shared_with_backbone:
                        param.requires_grad_(False)
        if self.rank == 0:
            logger.info("Loaded %s MTP modules %s with target offsets %s", arch, names, self.mtp_target_offsets)
        return module

    def forward_backward_batch(self, data, loss_function, forward_only=False):
        if forward_only or not (self.model_config.mtp.enable and self.model_config.mtp.enable_train):
            return super().forward_backward_batch(data, loss_function, forward_only)
        data = data.copy()
        targets = _packed_mtp_targets(data, self.mtp_target_offsets, self.mtp_ignored_ids)
        counts = (targets.values() != -100).sum(0).to(self.device_mesh.device_type)
        torch.distributed.all_reduce(counts, group=self.get_data_parallel_group())
        global_counts = tuple(counts.tolist())
        if any(global_counts):
            data["mtp_targets"] = targets
            tu.assign_non_tensor(data, mtp_global_counts=global_counts)
        output = super().forward_backward_batch(data, loss_function, forward_only)
        if not any(global_counts):
            from verl.utils.metric import Metric

            for depth in range(1, len(global_counts) + 1):
                output["metrics"][f"mtp/loss_{depth}"] = Metric("sum", 0)
                output["metrics"][f"mtp/valid_tokens_{depth}"] = Metric("sum", 0)
        return output

    def _build_module(self):
        # Do not let verl's Qwen VLM monkey patch slice the text model before
        # FSDP-Turbo's post-fusion model patch does the CP split.
        cp_size = self.ulysses_sequence_parallel_size
        self.ulysses_sequence_parallel_size = 1
        try:
            return super()._build_module()
        finally:
            self.ulysses_sequence_parallel_size = cp_size

    def _build_fsdp_module(self, module):
        from fsdp_turbo.fsdp_turbo import FSDPTurbo

        full_state = module.state_dict()
        config = self.fsdp_turbo_config
        if self.model_config.mtp.enable:
            plan = _mtp_fsdp_plan(module, config.distributed.fsdp_plan)
            config = replace(config, distributed=replace(config.distributed, fsdp_plan=plan))
        module = FSDPTurbo(config, module).model
        offload_policy = None
        if self.engine_config.offload_policy or self.engine_config.forward_only:
            self._is_offload_param = False
            self._is_offload_optimizer = False
            offload_policy = True
            self._uses_fsdp2_cpu_offload_policy = True
        fsdp2_load_full_state_dict(module, full_state, None, offload_policy)

        return module

    def _is_ulysses_enabled(self):
        return self._parallel_state.is_group_enable("ulysses")

    def _process_ulysses_config(self):
        if self.ulysses_sequence_parallel_size > 1:
            raise ValueError(
                "Do not enable both FSDP-Turbo CP and verl Ulysses SP. "
                "Use fsdp_kwargs.distributed.ulysses_parallel_size for Turbo CP "
                "and set ulysses_sequence_parallel_size=1."
            )

        self.model_config.hf_config._attn_implementation = "eager"
        self.ulysses_sequence_parallel_size = self._parallel_state.get_ulysses_group_size()
        self.ulysses_parallel_group = self._parallel_state.get_ulysses_group()
        self.use_ulysses_sp = True

    def get_data_parallel_rank(self):
        if not hasattr(self, "_parallel_state"):
            return super().get_data_parallel_rank()
        return self._parallel_state.get_data_rank()

    def get_data_parallel_size(self):
        if not hasattr(self, "_parallel_state"):
            return super().get_data_parallel_size()
        return self._parallel_state.get_data_group_size()

    def get_data_parallel_group(self):
        if not hasattr(self, "_parallel_state"):
            return super().get_data_parallel_group()
        return self._parallel_state.get_data_group()

    def is_mp_src_rank_with_outputs(self):
        if not hasattr(self, "_parallel_state"):
            return super().is_mp_src_rank_with_outputs()
        is_collect = self._parallel_state.get_tp_rank() == 0
        if self._is_ulysses_enabled():
            is_collect = is_collect and self._parallel_state.get_ulysses_rank() == 0
        return is_collect

    @contextmanager
    def _gradient_sync_context(self, *, is_last_micro_batch: bool):
        # FSDP-Turbo owns gradient synchronization.
        yield

    def optimizer_step(self):
        """
        Clip gradients, skip update if non-finite, and step optimizer.

        Returns:
            grad_norm (float): Norm of gradients before clipping.
        """
        assert self.optimizer_config.clip_grad is not None

        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__.
        scaler = getattr(self, "scaler", None)

        # Unscale gradients before clip so the clip threshold is applied to true gradient
        # magnitudes, not scaled ones. scaler.step() will skip the update if any grad is inf/nan.
        if scaler is not None:
            scaler.unscale_(self.optimizer)

        from fsdp_turbo.training.clip_grads import clip_grad_norm

        grad_norm_value = clip_grad_norm(model=self.module, max_norm=self.optimizer_config.clip_grad)
        grad_norm = torch.tensor(grad_norm_value, device=next(self.module.parameters()).device, dtype=torch.float32)

        if scaler is not None:
            # scaler handles inf/nan skipping internally via _check_inf_per_device.
            scaler.step(self.optimizer)
            scaler.update()
        else:
            # if grad_norm is not finite, skip the update
            if not torch.isfinite(grad_norm):
                print(f"WARN: grad_norm is not finite: {grad_norm}")
                self.optimizer.zero_grad()
            else:
                self.optimizer.step()

        if self._qat_enabled:
            from verl.utils.qat.core import invalidate_all_scales

            invalidate_all_scales(self.module)

        return grad_norm.item()
