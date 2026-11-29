import importlib.util
from pathlib import Path

import pytest
import torch


def load_helper():
    path = Path(__file__).resolve().parents[1] / "workers/worker.py"
    spec = importlib.util.spec_from_file_location("checkpoint_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_alignscore_state


def tiny_model():
    model = torch.nn.Module()
    model.base_model = torch.nn.Module()
    model.base_model.embeddings = torch.nn.Module()
    model.base_model.embeddings.register_buffer(
        "position_ids", torch.arange(8).expand(1, -1), persistent=False
    )
    model.weight = torch.nn.Parameter(torch.zeros(2))
    return model


def test_legacy_nonpersistent_positions_are_verified_and_all_weights_loaded():
    model = tiny_model()
    state = {"weight": torch.ones(2), "base_model.embeddings.position_ids": torch.arange(8).expand(1, -1)}
    load_helper()(model, state)
    assert torch.equal(model.weight, torch.ones(2))
    assert torch.equal(model.base_model.embeddings.position_ids, state["base_model.embeddings.position_ids"])


def test_legacy_positions_with_different_values_are_rejected():
    with pytest.raises(ValueError, match="incompatible position_ids"):
        load_helper()(
            tiny_model(), {"weight": torch.ones(2), "base_model.embeddings.position_ids": torch.ones((1, 8))}
        )


def test_learned_parameter_mismatches_remain_strict():
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_helper()(tiny_model(), {"weight": torch.ones(2), "extra_trained_weight": torch.ones(2)})
    with pytest.raises(RuntimeError, match="Missing key"):
        load_helper()(tiny_model(), {})
