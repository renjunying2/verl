# Copyright 2026 Huawei Technologies Co., Ltd.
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

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead, _mtp_fsdp_plan, _packed_mtp_targets


@pytest.mark.parametrize("padded", [False, True])
def test_packed_targets_preserve_response_gaps_and_sample_boundaries(padded):
    tokens = [[0, 1, 2, 3, 4], [5, 6, 7], [8]]
    masks = [[1, 0, 1], [1, 1], []]

    def jagged(rows):
        return torch.nested.nested_tensor([torch.tensor(row, dtype=torch.long) for row in rows], layout=torch.jagged)

    data = TensorDict({"input_ids": jagged(tokens), "loss_mask": jagged(masks)}, batch_size=[3])
    if padded:
        data["loss_mask"] = data["loss_mask"].to_padded_tensor(0)
        data["attention_mask"] = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1, 0, 0, 0]])
    data["mtp_targets"] = _packed_mtp_targets(data, offsets=(2, 3), ignored_ids=(7,))
    expected = [[2, -100], [-100, 4], [4, -100]] + [[-100, -100]] * 6
    torch.testing.assert_close(data["mtp_targets"].values(), torch.tensor(expected))
    chunks = tu.chunk_tensordict(data, 3)
    torch.testing.assert_close(torch.cat([chunk["mtp_targets"].values() for chunk in chunks]), torch.tensor(expected))


def test_shard_plan_preserves_aliases_and_prefetch_order():
    config = pytest.importorskip("fsdp_turbo.fsdp_turbo_config")
    model = torch.nn.Module()
    model.embedding = torch.nn.Embedding(12, 8)
    model.head = torch.nn.Linear(8, 12, bias=False)
    model.head.weight = model.embedding.weight
    model.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)])
    model.predictor = torch.nn.Linear(8, 8)
    model.mtp_module_names = ("predictor",)
    patterns = {"embedding": {}, "head": {}, "layers.{*}": {}, "layers.1": {"reshard_after_forward": False}}
    plan = config.FSDPPlanConfig(apply_modules=patterns, prefetch_modules=list(reversed(patterns)))
    actual = _mtp_fsdp_plan(model, plan)
    assert actual.apply_modules == {"layers.0": {}, "layers.1": {"reshard_after_forward": False}, "predictor": {}}
    assert actual.prefetch_modules == ["layers.1", "layers.0", "predictor"]
    assert plan.apply_modules == patterns


def test_load_only_freezes_exclusive_parameters_and_rejects_missing_weights(monkeypatch):
    registry = pytest.importorskip("fsdp_turbo.models.utils")
    info = {"missing_keys": set(), "unexpected_keys": set()}

    class TwoDepthActor(torch.nn.Module):
        mtp_module_names = ("predictor",)
        mtp_target_offsets = (2, 3)
        mtp_loss_weights = (0.7, 0.3)

        @classmethod
        def from_pretrained(cls, *, output_loading_info):
            assert output_loading_info
            model = cls()
            model.embedding = torch.nn.Embedding(8, 4)
            model.predictor = torch.nn.Module()
            model.predictor.embedding = model.embedding
            model.predictor.output = torch.nn.Linear(4, 8, bias=False)
            return model, info

    monkeypatch.setattr(registry, "get_model_by_name", {"toy_mtp": TwoDepthActor}.get)
    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine.rank = 0
    engine.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="toy"), mtp=SimpleNamespace(enable=True, enable_train=False)
    )
    model = engine._load_language_model()
    assert model.embedding.weight.requires_grad
    assert not model.predictor.output.weight.requires_grad
    assert engine.mtp_loss_weights == (0.7, 0.3)
    info["missing_keys"].add("predictor.output.weight")
    with pytest.raises(ValueError, match="predictor.output.weight"):
        engine._load_language_model()
