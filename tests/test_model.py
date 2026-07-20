from __future__ import annotations

import torch

from pmt.metrics import pmt_loss
from pmt.model import PMTConfig, PersistentMemoryTransformer


def test_model_shapes_and_loss_are_finite() -> None:
    config = PMTConfig(
        input_dim=18,
        num_classes=8,
        d_model=32,
        nhead=4,
        transformer_layers=1,
        ff_dim=64,
        memory_slots=4,
        modes=3,
        future_steps=6,
        history_steps=5,
        dropout=0.0,
    )
    model = PersistentMemoryTransformer(config)
    history = torch.randn(4, 5, 18)
    class_id = torch.tensor([0, 1, 2, 3])
    baseline = torch.randn(4, 6, 2)
    future = torch.randn(4, 6, 2)
    output = model(history, class_id, baseline, return_memory=True)
    assert output["trajectories"].shape == (4, 3, 6, 2)
    assert output["routing"].shape == (4, 5, 4)
    assert torch.allclose(output["routing"].sum(dim=-1), torch.ones(4, 5), atol=1e-5)
    loss, pieces = pmt_loss(
        output,
        future,
        class_id,
        {"class": 0.1, "mode": 0.25, "diversity": 0.02, "endpoint": 0.2},
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in pieces.values())
