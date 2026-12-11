"""Waypoint policies for the ego and neighbour history tensor contract."""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from hwil.config import Config
from hwil.language import WordTokenizer
from hwil.models_pixels import PixelHistoryEncoder
from hwil.pixels import PIXEL_POLICY_TYPES, PIXEL_SPEED_POLICY

_VEHICLE_FEATURES = 6
_WAYPOINT_COORDINATES = 2


class MLPPolicy(nn.Module):
    """Predict waypoints from the latest ego state and mean neighbour state."""

    def __init__(self, *, prediction_steps: int, hidden_dims: Sequence[int]) -> None:
        super().__init__()
        self.prediction_steps = prediction_steps
        layers = []
        width = 2 * _VEHICLE_FEATURES
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(width, hidden_dim), nn.ReLU()))
            width = hidden_dim
        layers.append(nn.Linear(width, prediction_steps * _WAYPOINT_COORDINATES))
        self.network = nn.Sequential(*layers)

    def forward(self, batch: Mapping[str, Tensor]) -> Tensor:
        ego = batch["ego_hist"][:, -1]
        neighbors = batch["nbr_hist"][:, -1]
        mask = batch["nbr_mask"][:, -1, :, None]
        pooled = neighbors.masked_fill(~mask, 0.0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        predictions = self.network(torch.cat((ego, pooled), dim=-1))
        return predictions.unflatten(-1, (self.prediction_steps, _WAYPOINT_COORDINATES))


class CausalTransformerPolicy(nn.Module):
    """Predict waypoints from causally encoded frame tokens."""

    def __init__(
        self,
        *,
        history_frames: int,
        prediction_steps: int,
        neighbor_hidden_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        language: bool = False,
        instruction_vocab_size: int | None = None,
        instruction_max_length: int | None = None,
    ) -> None:
        super().__init__()
        self.prediction_steps = prediction_steps
        self.nhead = nhead
        self.neighbor_encoder = nn.Sequential(
            nn.Linear(_VEHICLE_FEATURES, neighbor_hidden_dim),
            nn.ReLU(),
            nn.Linear(neighbor_hidden_dim, neighbor_hidden_dim),
        )
        self.frame_projection = nn.Linear(_VEHICLE_FEATURES + neighbor_hidden_dim, d_model)
        self.time_embedding = nn.Embedding(history_frames, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.waypoint_head = nn.Linear(d_model, prediction_steps * _WAYPOINT_COORDINATES)
        self.instruction_embedding = None
        if language:
            if not instruction_vocab_size or not instruction_max_length:
                raise ValueError("Language conditioning requires tokenizer dimensions")
            self.instruction_embedding = nn.Embedding(
                instruction_vocab_size, d_model, padding_idx=WordTokenizer.PAD_ID
            )
            self.instruction_position = nn.Embedding(instruction_max_length, d_model)

    def encode_history(
        self,
        batch: Mapping[str, Tensor],
        *,
        prefix_tokens: Tensor | None = None,
        prefix_mask: Tensor | None = None,
    ) -> Tensor:
        """Return frame states, optionally after prepending embedded tokens.

        Prefix tokens have shape (B, L, d_model). An optional (B, L) boolean
        mask marks real prefix tokens with True. Frame time indices stay fixed.
        """
        ego = batch["ego_hist"]
        mask = batch["nbr_mask"][..., None]
        neighbors = batch["nbr_hist"].masked_fill(~mask, 0.0)
        encoded = self.neighbor_encoder(neighbors).masked_fill(~mask, -torch.inf)
        pooled = encoded.amax(dim=2).masked_fill(~mask.any(dim=2), 0.0)
        frame_tokens = self.frame_projection(torch.cat((ego, pooled), dim=-1))
        history_frames = frame_tokens.size(1)
        positions = torch.arange(history_frames, device=ego.device)
        tokens = frame_tokens + self.time_embedding(positions)

        if prefix_tokens is not None:
            if prefix_mask is not None:
                prefix_tokens = prefix_tokens.masked_fill(~prefix_mask[..., None], 0.0)
            tokens = torch.cat((prefix_tokens, tokens), dim=1)
        elif prefix_mask is not None:
            raise ValueError("prefix_mask requires prefix_tokens")

        steps = torch.arange(tokens.size(1), device=tokens.device)
        attention_mask = steps[None, :] > steps[:, None]
        if prefix_mask is not None:
            masked_keys = torch.nn.functional.pad(~prefix_mask, (0, history_frames))
            # Padded queries can attend to themselves so every row has a valid key.
            blocked = masked_keys[:, None, :] & (steps[None, :] != steps[:, None])
            attention_mask = (attention_mask | blocked).repeat_interleave(self.nhead, dim=0)

        return self.encoder(tokens, mask=attention_mask)[:, -history_frames:]

    def forward(
        self,
        batch: Mapping[str, Tensor],
        *,
        prefix_tokens: Tensor | None = None,
        prefix_mask: Tensor | None = None,
    ) -> Tensor:
        if self.instruction_embedding is not None and prefix_tokens is None:
            if prefix_mask is not None:
                raise ValueError("prefix_mask requires prefix_tokens")
            ids = batch["instr_tokens"]
            mask = batch["instr_mask"]
            occupied = mask.any(dim=0).nonzero(as_tuple=True)[0]
            if occupied.numel():
                # Batch-wide trailing padding cannot change any frame's attention.
                length = int(occupied[-1]) + 1
                positions = torch.arange(length, device=ids.device)
                prefix_tokens = self.instruction_embedding(
                    ids[:, :length]
                ) + self.instruction_position(positions)
                prefix_mask = mask[:, :length]
        hidden = self.encode_history(batch, prefix_tokens=prefix_tokens, prefix_mask=prefix_mask)
        predictions = self.waypoint_head(hidden[:, -1])
        return predictions.unflatten(-1, (self.prediction_steps, _WAYPOINT_COORDINATES))


class PixelPolicy(nn.Module):
    """Predict waypoints from grayscale history with optional speed and instruction inputs."""

    def __init__(
        self,
        *,
        history_frames: int,
        prediction_steps: int,
        d_model: int,
        use_ego_speed: bool = False,
        language: bool = False,
        instruction_vocab_size: int | None = None,
        instruction_max_length: int | None = None,
        vision_embedding_dim: int | None = None,
        text_embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.prediction_steps = prediction_steps
        self.use_ego_speed = use_ego_speed
        self.history_frames = history_frames
        self.vision_embedding_dim = vision_embedding_dim
        self.text_embedding_dim = text_embedding_dim
        self.encoder = (
            PixelHistoryEncoder(history_frames=history_frames, d_model=d_model)
            if vision_embedding_dim is None
            else nn.Sequential(
                nn.Flatten(start_dim=1),
                nn.Linear(history_frames * vision_embedding_dim, d_model),
                nn.ReLU(),
            )
        )
        self.waypoint_head = nn.Linear(
            d_model + int(use_ego_speed), prediction_steps * _WAYPOINT_COORDINATES
        )
        if self.use_ego_speed:
            self.register_buffer("ego_speed_mean", torch.tensor(0.0))
            self.register_buffer("ego_speed_std", torch.tensor(1.0))
        self.instruction_embedding = None
        self.instruction_projection = None
        if language:
            if text_embedding_dim is None:
                if not instruction_vocab_size or not instruction_max_length:
                    raise ValueError("Language conditioning requires tokenizer dimensions")
                self.instruction_embedding = nn.Embedding(
                    instruction_vocab_size, d_model, padding_idx=WordTokenizer.PAD_ID
                )
                self.instruction_max_length = instruction_max_length
            else:
                self.instruction_projection = nn.Linear(text_embedding_dim, d_model)
            self.instruction_fusion = nn.Sequential(
                nn.Linear(self.waypoint_head.in_features + d_model, self.waypoint_head.in_features),
                nn.ReLU(),
            )

    def fit_ego_speed_normalizer(self, train_speeds: Tensor, *, std_floor: float) -> None:
        """Fit persistent scalar statistics on the training window anchors."""
        speeds = train_speeds.to(torch.float64)
        if not len(speeds) or not speeds.isfinite().all():
            raise ValueError("Training ego speeds must be nonempty and finite")
        std, mean = torch.std_mean(speeds, correction=0)
        self.ego_speed_mean.copy_(mean)
        self.ego_speed_std.copy_(std.clamp_min(std_floor))

    def forward(self, batch: Mapping[str, Tensor]) -> Tensor:
        frame_key = "pixels" if self.vision_embedding_dim is None else "vision_features"
        frames = batch.get(frame_key)
        if frames is None:
            raise ValueError(f"PixelPolicy requires {frame_key} in the batch")
        if self.vision_embedding_dim is not None and frames.shape[1:] != (
            self.history_frames,
            self.vision_embedding_dim,
        ):
            raise ValueError("Vision features must have shape (B, K, D)")
        embedding = self.encoder(frames)
        if self.use_ego_speed:
            speed = batch.get("ego_speed")
            if speed is None or speed.shape != (len(frames), 1):
                raise ValueError("PixelPolicy requires current ego_speed with shape (B, 1)")
            normalized = (speed.to(embedding) - self.ego_speed_mean) / self.ego_speed_std
            embedding = torch.cat((embedding, normalized), dim=-1)
        instruction = None
        if self.instruction_projection is not None:
            instruction = self.instruction_projection(batch["instr_features"])
        elif self.instruction_embedding is not None:
            tokens = batch["instr_tokens"]
            mask = batch["instr_mask"]
            instruction_shape = (len(frames), self.instruction_max_length)
            if tokens.shape != instruction_shape or mask.shape != instruction_shape:
                raise ValueError("Instruction shape must match the image batch and tokenizer")
            words = self.instruction_embedding(tokens).masked_fill(~mask[..., None], 0.0)
            instruction = words.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        if instruction is not None:
            embedding = self.instruction_fusion(torch.cat((embedding, instruction), dim=-1))
        predictions = self.waypoint_head(embedding)
        return predictions.unflatten(-1, (self.prediction_steps, _WAYPOINT_COORDINATES))


type WaypointPolicy = MLPPolicy | CausalTransformerPolicy | PixelPolicy


def build_model(config: Config) -> WaypointPolicy:
    """Build a policy from the model settings and shared sequence dimensions."""
    settings = dict(config["model"])
    model_type = settings.pop("type")
    sequence = config["sequence"]
    if model_type == "mlp":
        return MLPPolicy(prediction_steps=sequence["prediction_steps"], **settings)
    if model_type == "transformer":
        return CausalTransformerPolicy(
            history_frames=sequence["history_frames"],
            prediction_steps=sequence["prediction_steps"],
            **settings,
        )
    if model_type in PIXEL_POLICY_TYPES:
        return PixelPolicy(
            history_frames=sequence["history_frames"],
            prediction_steps=sequence["prediction_steps"],
            use_ego_speed=model_type == PIXEL_SPEED_POLICY,
            **settings,
        )
    raise ValueError(f"Unknown model type: {model_type!r}")
