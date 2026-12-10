"""CNN encoder for rendered grayscale histories."""

import torch
from torch import Tensor, nn


def _pool_weights(size: int, bins: int, values: Tensor) -> Tensor:
    positions = torch.arange(size, device=values.device)
    edges = torch.arange(bins, device=values.device)
    left = edges * size // bins
    right = ((edges + 1) * size + bins - 1) // bins
    assigned = (positions >= left[:, None]) & (positions < right[:, None])
    return assigned.to(values.dtype) / (right - left)[:, None]


class _AdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """Use the same pooling bins with a deterministic CUDA backward pass."""

    def forward(self, values: Tensor) -> Tensor:
        if values.device.type != "cuda":
            return super().forward(values)
        height, width = values.shape[-2:]
        rows, columns = self.output_size
        row_weights = _pool_weights(height, rows, values)
        column_weights = _pool_weights(width, columns, values)
        return (row_weights @ values) @ column_weights.T


class PixelHistoryEncoder(nn.Module):
    """Map a (B, K, W, H) uint8 history to a (B, d_model) waypoint-head embedding."""

    def __init__(self, *, history_frames: int, d_model: int) -> None:
        super().__init__()
        self.history_frames = history_frames
        self.features = nn.Sequential(
            nn.Conv2d(history_frames, 16, kernel_size=5, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            _AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
        )
        self.projection = nn.Linear(32 * 4 * 8, d_model)

    def forward(self, frames: Tensor) -> Tensor:
        if frames.ndim != 4 or frames.size(1) != self.history_frames or frames.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 frames with shape (B, {self.history_frames}, W, H)")
        # HighwayEnv returns width before height. Conv2d uses height before width.
        pixels = frames.transpose(-1, -2).to(dtype=self.projection.weight.dtype) / 255.0
        return self.projection(self.features(pixels))
