"""Waypoint loss and displacement metrics."""

import torch
from torch import Tensor
from torch.nn import functional as F


def ade(pred: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    """Return mean L2 distance in metres over valid waypoints.

    Inputs have shape (..., N, 2). The optional boolean mask has shape (..., N),
    with True for valid targets. A fully masked input returns zero.
    """
    if mask is None:
        return torch.linalg.vector_norm(pred - target, dim=-1).mean()

    distances = torch.linalg.vector_norm(pred[mask] - target[mask], dim=-1)
    return distances.sum() / max(distances.numel(), 1)


def fde(pred: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    """Return mean L2 distance in metres at each trajectory's last valid waypoint.

    A trajectory without valid targets is skipped. A fully masked input returns zero.
    """
    if mask is None:
        return torch.linalg.vector_norm(pred[..., -1, :] - target[..., -1, :], dim=-1).mean()

    steps = torch.arange(pred.size(-2), device=pred.device)
    last_valid = torch.where(mask, steps, -1).amax(dim=-1, keepdim=True)
    final_mask = (steps == last_valid) & mask
    return ade(pred, target, final_mask)


def l1_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Return mean absolute coordinate error on normalized waypoints."""
    return F.l1_loss(pred, target)
