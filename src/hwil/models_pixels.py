"""CNN encoder for rendered grayscale histories."""

import torch
from torch import Tensor, nn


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
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
        )
        self.projection = nn.Linear(32 * 4 * 8, d_model)

    def forward(self, frames: Tensor) -> Tensor:
        if frames.ndim != 4 or frames.size(1) != self.history_frames or frames.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 frames with shape (B, {self.history_frames}, W, H)")
        # HighwayEnv returns width before height. Conv2d uses height before width.
        pixels = frames.transpose(-1, -2).to(dtype=self.projection.weight.dtype) / 255.0
        return self.projection(self.features(pixels))
