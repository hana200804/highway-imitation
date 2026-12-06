import pytest
import torch

from hwil.metrics import ade, fde, l1_loss


def test_displacement_metrics_in_metres():
    pred = torch.tensor([[[3.0, 4.0], [0.0, 1.0]], [[0.0, 0.0], [6.0, 8.0]]])
    target = torch.zeros_like(pred)

    assert ade(pred, target).item() == 4.0
    assert fde(pred, target).item() == 5.5
    assert ade(pred[0], target[0]).item() == 3.0
    assert fde(pred[0], target[0]).item() == 1.0


def test_displacement_metrics_with_masked_waypoints():
    pred = torch.tensor(
        [
            [[3.0, 4.0], [torch.nan, 0.0], [torch.nan, 0.0]],
            [[0.0, 1.0], [torch.nan, 0.0], [6.0, 8.0]],
            [[torch.nan, 0.0], [torch.nan, 0.0], [torch.nan, 0.0]],
        ]
    )
    target = torch.zeros_like(pred)
    mask = torch.tensor([[True, False, False], [True, False, True], [False, False, False]])

    assert ade(pred, target, mask).item() == pytest.approx(16 / 3)
    assert fde(pred, target, mask).item() == 7.5
    assert ade(pred[2], target[2], mask[2]).item() == 0.0
    assert fde(pred[2], target[2], mask[2]).item() == 0.0


def test_normalized_l1_averages_coordinates():
    pred = torch.tensor([[[3.0, -4.0], [0.0, 1.0]]])

    assert l1_loss(pred, torch.zeros_like(pred)).item() == 2.0
