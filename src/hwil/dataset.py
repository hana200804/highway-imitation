"""Windowed imitation-learning dataset, feature normalizer, and DataLoader builders."""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from hwil.config import Config, resolve_data_root
from hwil.data import load_data_config
from hwil.language_dataset import LanguageWindowDataset, load_language_artifacts
from hwil.pixels import PIXEL_POLICY_TYPES, PIXEL_SPEED_POLICY, build_pixel_history
from hwil.pretrained import bind_embedding_caches, cache_path, load_text_features
from hwil.split import (
    SPLIT_NAMES,
    EpisodeId,
    assert_episode_files_disjoint,
    episode_file,
    load_split,
    parse_episode_int_id,
    save_split,
    split_episodes,
)
from hwil.transforms import heading_world_to_ego, vectors_world_to_ego, world_to_ego

EGO_FEATURE_DIM = 6
EGO_SPEED_INDEX = 3
NBR_FEATURE_DIM = 6
TARGET_DIM = 2
EXPERT_FUTURE_FIELDS = frozenset({"expert_future", "expert_future_valid"})


def load_dataset_config(path: str | Path) -> Config:
    """Resolve the dataset YAML config."""
    return load_data_config(path)


def compute_file_sha256(path: str | Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset_metadata(dataset_dir: str | Path) -> Config:
    """Read ``metadata.json`` from a versioned dataset directory."""
    meta_path = Path(dataset_dir) / "metadata.json"
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {meta_path}")
    return raw


def kept_episode_entries(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return metadata entries for all kept episodes (``file`` is not ``None``)."""
    entries = metadata.get("episodes")
    if not isinstance(entries, list):
        raise ValueError("metadata['episodes'] must be a list")
    return [entry for entry in entries if entry.get("file") is not None]


def load_episode_npz(path: str | Path, *, load_pixels: bool = True) -> dict[str, np.ndarray]:
    """Load episode arrays, optionally skipping pixel decompression."""
    with np.load(Path(path), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files if load_pixels or key != "pixels"}


def assert_no_temporal_leakage(
    t_indices: np.ndarray,
    hist_indices: np.ndarray,
    target_indices: np.ndarray,
    num_frames: int,
) -> None:
    """Verify history uses only frames ``<= t`` and targets use only ``t+1 .. t+N``."""
    if t_indices.ndim != 1 or len(t_indices) == 0:
        raise ValueError("t_indices must be a non-empty 1D array")
    if hist_indices.ndim != 2 or hist_indices.shape[0] != len(t_indices):
        raise ValueError("hist_indices must have shape (num_windows, history_frames)")
    if target_indices.ndim != 2 or target_indices.shape[0] != len(t_indices):
        raise ValueError("target_indices must have shape (num_windows, prediction_steps)")

    prediction_steps = target_indices.shape[1]
    t_col = t_indices[:, None]

    if np.any(hist_indices < 0) or np.any(hist_indices > t_col):
        raise ValueError("Temporal leakage detected: history indices exceed current frame t or < 0")
    if not np.array_equal(hist_indices[:, -1], t_indices):
        raise ValueError("Last history frame must equal current anchor frame t")
    if np.any(target_indices < t_col + 1) or np.any(target_indices > t_col + prediction_steps):
        raise ValueError("Target indices must lie strictly in [t + 1, t + N]")
    if np.any(target_indices >= num_frames):
        raise ValueError("Target indices exceed episode length")
    if np.any(hist_indices.max(axis=1) >= target_indices.min(axis=1)):
        raise ValueError("Temporal leakage detected: history and target frame indices overlap")


def verified_window_indices(
    num_frames: int,
    history_frames: int = 5,
    prediction_steps: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build and leakage-check ``(t_indices, hist_indices, target_indices)`` for length ``T``."""
    if history_frames < 1 or prediction_steps < 1:
        raise ValueError("history_frames (K) and prediction_steps (N) must be >= 1")
    min_required = history_frames + prediction_steps
    if num_frames < min_required:
        raise ValueError(
            f"Episode has {num_frames} frames, fewer than K + N = {min_required} required"
        )

    t_indices = np.arange(history_frames - 1, num_frames - prediction_steps, dtype=np.int64)
    hist_offsets = np.arange(-history_frames + 1, 1, dtype=np.int64)[None, :]
    target_offsets = np.arange(1, prediction_steps + 1, dtype=np.int64)[None, :]

    hist_indices = t_indices[:, None] + hist_offsets
    target_indices = t_indices[:, None] + target_offsets
    assert_no_temporal_leakage(t_indices, hist_indices, target_indices, num_frames)
    return t_indices, hist_indices, target_indices


@dataclass(frozen=True)
class EpisodeWindows:
    """Precomputed ego-frame numpy arrays for all valid windows of one or more episodes."""

    ego_hist: np.ndarray  # (W, K, 6) float32
    nbr_hist: np.ndarray  # (W, K, M, 6) float32
    nbr_mask: np.ndarray  # (W, K, M) bool
    target: np.ndarray  # (W, N, 2) float32
    episode_id: np.ndarray  # (W,) int64
    t: np.ndarray  # (W,) int64
    timestamp: np.ndarray  # (W,) float64


def _align_neighbor_slots(
    neighbors: np.ndarray,
    neighbor_mask: np.ndarray,
    max_neighbors: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    num_frames, stored_m, feat_dim = neighbors.shape
    if feat_dim != 5:
        raise ValueError(f"Expected neighbors shape (T, M, 5), got {neighbors.shape}")
    if neighbor_mask.shape != (num_frames, stored_m):
        raise ValueError(
            f"neighbor_mask shape {neighbor_mask.shape} does not match {neighbors.shape[:2]}"
        )
    target_m = stored_m if max_neighbors is None else int(max_neighbors)
    if target_m < 1:
        raise ValueError("max_neighbors (M) must be >= 1")
    if target_m <= stored_m:
        return neighbors[:, :target_m], neighbor_mask[:, :target_m]

    pad_m = target_m - stored_m
    padded_neighbors = np.pad(neighbors, ((0, 0), (0, pad_m), (0, 0)), mode="constant")
    padded_mask = np.pad(
        neighbor_mask, ((0, 0), (0, pad_m)), mode="constant", constant_values=False
    )
    return padded_neighbors, padded_mask


def _transform_history(
    ego_hist_world: np.ndarray, neighbors: np.ndarray, nbr_mask_win: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a batch of world-frame histories into their final ego frames."""
    anchor_xy = ego_hist_world[:, -1, 0:2]
    anchor_heading = ego_hist_world[:, -1, 2]
    ego_xy_ego = world_to_ego(
        ego_hist_world[..., 0:2], anchor_xy[:, None, :], anchor_heading[:, None]
    )
    ego_h_ego = heading_world_to_ego(ego_hist_world[..., 2], anchor_heading[:, None])
    ego_vel_ego = vectors_world_to_ego(ego_hist_world[..., 4:6], anchor_heading[:, None])
    ego_hist_feat = np.concatenate(
        [
            ego_xy_ego,
            np.cos(ego_h_ego)[..., None],
            np.sin(ego_h_ego)[..., None],
            ego_vel_ego,
        ],
        axis=-1,
    ).astype(np.float32)

    nbr_hist_world = np.where(nbr_mask_win[..., None], neighbors, 0.0)
    nbr_xy_ego = world_to_ego(
        nbr_hist_world[..., 0:2],
        anchor_xy[:, None, None, :],
        anchor_heading[:, None, None],
    )
    nbr_h_ego = heading_world_to_ego(nbr_hist_world[..., 2], anchor_heading[:, None, None])
    nbr_vel_ego = vectors_world_to_ego(nbr_hist_world[..., 3:5], anchor_heading[:, None, None])
    nbr_hist_feat = np.concatenate(
        [
            nbr_xy_ego,
            np.cos(nbr_h_ego)[..., None],
            np.sin(nbr_h_ego)[..., None],
            nbr_vel_ego,
        ],
        axis=-1,
    )
    nbr_hist_feat = np.where(nbr_mask_win[..., None], nbr_hist_feat, 0.0).astype(np.float32)
    return ego_hist_feat, nbr_hist_feat


def build_history(
    ego: np.ndarray, neighbors: np.ndarray, neighbor_mask: np.ndarray
) -> dict[str, np.ndarray]:
    """Build one policy input window from K observed frames, without future targets."""
    ego_hist, nbr_hist = _transform_history(ego[None], neighbors[None], neighbor_mask[None])
    return {"ego_hist": ego_hist[0], "nbr_hist": nbr_hist[0], "nbr_mask": neighbor_mask}


def _episode_pixels(episode: Mapping[str, np.ndarray]) -> np.ndarray:
    frames = episode["pixels"]
    if frames.ndim != 3 or frames.dtype != np.uint8 or len(frames) != len(episode["ego"]):
        raise ValueError("Expected uint8 pixels (T, W, H) aligned with the ego frames")
    return frames


def build_episode_windows(
    episode: Mapping[str, np.ndarray],
    *,
    episode_id: EpisodeId = 0,
    history_frames: int = 5,
    prediction_steps: int = 10,
    max_neighbors: int | None = None,
) -> EpisodeWindows:
    """Construct ``K``-history / ``N``-target windows for one episode in frame-``t`` ego coords."""
    ego = np.asarray(episode["ego"])
    timestamps = np.asarray(episode["t"], dtype=np.float64)
    neighbors = np.asarray(episode["neighbors"])
    neighbor_mask = np.asarray(episode["neighbor_mask"], dtype=np.bool_)

    if ego.ndim != 2 or ego.shape[1] != 6:
        raise ValueError(f"Expected ego shape (T, 6), got {ego.shape}")
    num_frames = ego.shape[0]
    if timestamps.shape != (num_frames,):
        raise ValueError(f"Expected t shape ({num_frames},), got {timestamps.shape}")

    neighbors, neighbor_mask = _align_neighbor_slots(neighbors, neighbor_mask, max_neighbors)
    expert_fields = EXPERT_FUTURE_FIELDS & episode.keys()
    if expert_fields:
        if expert_fields != EXPERT_FUTURE_FIELDS:
            raise ValueError("Relabelled episodes require expert_future and expert_future_valid")
        if history_frames < 1 or prediction_steps < 1:
            raise ValueError("history_frames (K) and prediction_steps (N) must be >= 1")
        future = np.asarray(episode["expert_future"])
        valid = np.asarray(episode["expert_future_valid"])
        if future.shape != (num_frames, prediction_steps, 6):
            raise ValueError(f"Expected expert_future shape ({num_frames}, {prediction_steps}, 6)")
        if valid.shape != (num_frames,) or valid.dtype != np.bool_:
            raise ValueError(f"Expected boolean expert_future_valid shape ({num_frames},)")
        # A cloned future is independent of the remaining length of the live episode.
        first_t = history_frames - 1
        t_indices = np.flatnonzero(valid[first_t:]) + first_t
        hist_indices = t_indices[:, None] + np.arange(-first_t, 1, dtype=np.int64)
        labeled_futures = future[t_indices]
        if not np.isfinite(labeled_futures).all():
            raise ValueError("Valid expert futures must be finite")
        target_world_xy = labeled_futures[..., :2]
    else:
        t_indices, hist_indices, target_indices = verified_window_indices(
            num_frames, history_frames=history_frames, prediction_steps=prediction_steps
        )
        target_world_xy = ego[target_indices, :2]
    nbr_mask_win = neighbor_mask[hist_indices]
    ego_hist_feat, nbr_hist_feat = _transform_history(
        ego[hist_indices], neighbors[hist_indices], nbr_mask_win
    )
    # Both recorded expert motion and cloned futures are expressed at the live anchor pose.
    anchor_xy = ego[t_indices, 0:2]
    anchor_heading = ego[t_indices, 2]
    target_ego_xy = world_to_ego(
        target_world_xy, anchor_xy[:, None, :], anchor_heading[:, None]
    ).astype(np.float32)

    ep_int = parse_episode_int_id(episode_id)
    return EpisodeWindows(
        ego_hist=ego_hist_feat,
        nbr_hist=nbr_hist_feat,
        nbr_mask=nbr_mask_win,
        target=target_ego_xy,
        episode_id=np.full(len(t_indices), ep_int, dtype=np.int64),
        t=t_indices,
        timestamp=timestamps[t_indices],
    )


def build_window(
    episode: Mapping[str, np.ndarray],
    t: int,
    *,
    episode_id: EpisodeId = 0,
    history_frames: int = 5,
    prediction_steps: int = 10,
    max_neighbors: int | None = None,
    include_ego_speed: bool = False,
) -> dict[str, Any]:
    """Construct one contract window at frame ``t`` without reading frames ``> t`` for inputs."""
    ego = np.asarray(episode["ego"])
    timestamps = np.asarray(episode["t"], dtype=np.float64)
    neighbors = np.asarray(episode["neighbors"])
    neighbor_mask = np.asarray(episode["neighbor_mask"], dtype=np.bool_)

    num_frames = ego.shape[0]
    expert_fields = EXPERT_FUTURE_FIELDS & episode.keys()
    observed_future_steps = 0 if expert_fields else prediction_steps
    max_t = num_frames - 1 - observed_future_steps
    if t < history_frames - 1 or t > max_t:
        raise ValueError(f"t={t} out of valid window range [{history_frames - 1}, {max_t}]")
    neighbors, neighbor_mask = _align_neighbor_slots(neighbors, neighbor_mask, max_neighbors)

    if not expert_fields:
        t_arr = np.asarray([t], dtype=np.int64)
        hist_idx = np.arange(t - history_frames + 1, t + 1, dtype=np.int64)[None, :]
        target_idx = np.arange(t + 1, t + prediction_steps + 1, dtype=np.int64)[None, :]
        assert_no_temporal_leakage(t_arr, hist_idx, target_idx, num_frames)

    sub_start = t - history_frames + 1
    sub_stop = t + observed_future_steps + 1
    sub_episode = {
        "ego": ego[sub_start:sub_stop],
        "t": timestamps[sub_start:sub_stop],
        "neighbors": neighbors[sub_start : t + 1],
        "neighbor_mask": neighbor_mask[sub_start : t + 1],
    }
    if expert_fields:
        for key in expert_fields:
            sub_episode[key] = np.asarray(episode[key])[sub_start:sub_stop]
    else:
        # Pad future neighbor slots without reading observations past the anchor.
        sub_episode["neighbors"] = np.pad(
            sub_episode["neighbors"], ((0, prediction_steps), (0, 0), (0, 0))
        )
        sub_episode["neighbor_mask"] = np.pad(
            sub_episode["neighbor_mask"], ((0, prediction_steps), (0, 0))
        )
    win = build_episode_windows(
        sub_episode,
        episode_id=episode_id,
        history_frames=history_frames,
        prediction_steps=prediction_steps,
        max_neighbors=neighbors.shape[1],
    )
    if not len(win.t):
        raise ValueError(f"No valid expert future at frame t={t}")
    extras = {}
    if "pixels" in episode:
        extras["pixels"] = build_pixel_history(
            _episode_pixels(episode), t=t, history_frames=history_frames
        )
    if include_ego_speed:
        extras["ego_speed"] = np.asarray(
            ego[t, EGO_SPEED_INDEX : EGO_SPEED_INDEX + 1], dtype=np.float32
        )
    return {
        "ego_hist": win.ego_hist[0],
        "nbr_hist": win.nbr_hist[0],
        "nbr_mask": win.nbr_mask[0],
        "target": win.target[0],
        **extras,
        "meta": {
            "episode_id": int(win.episode_id[0]),
            "t": int(t),
            "timestamp": float(timestamps[t]),
        },
    }


@dataclass(frozen=True)
class Normalizer:
    """Per-feature mean/std normalizer fitted exclusively on training split windows."""

    ego_mean: np.ndarray
    ego_std: np.ndarray
    nbr_mean: np.ndarray
    nbr_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    std_floor: float = 1e-2
    data_version: str = ""
    split_file_sha256: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.std_floor) or self.std_floor <= 0.0:
            raise ValueError(f"std_floor must be positive and finite, got {self.std_floor}")
        for name, arr, expected in (
            ("ego_mean", self.ego_mean, (EGO_FEATURE_DIM,)),
            ("ego_std", self.ego_std, (EGO_FEATURE_DIM,)),
            ("nbr_mean", self.nbr_mean, (NBR_FEATURE_DIM,)),
            ("nbr_std", self.nbr_std, (NBR_FEATURE_DIM,)),
            ("target_mean", self.target_mean, (TARGET_DIM,)),
            ("target_std", self.target_std, (TARGET_DIM,)),
        ):
            if arr.shape != expected:
                raise ValueError(f"{name} must have shape {expected}, got {arr.shape}")

    @classmethod
    def fit(
        cls,
        train_source: "WindowDataset | EpisodeWindows",
        *,
        std_floor: float = 1e-2,
        data_version: str = "",
        split_file_sha256: str = "",
    ) -> "Normalizer":
        """Fit per-feature mean and std on unnormalized training windows only."""
        if not math.isfinite(std_floor) or std_floor <= 0.0:
            raise ValueError(f"std_floor must be positive and finite, got {std_floor}")

        if isinstance(train_source, WindowDataset):
            if train_source.normalizer is not None:
                raise ValueError("Normalizer.fit requires an unnormalized WindowDataset")
            ego_hist = train_source.raw_windows.ego_hist
            nbr_hist = train_source.raw_windows.nbr_hist
            nbr_mask = train_source.raw_windows.nbr_mask
            target = train_source.raw_windows.target
        elif isinstance(train_source, EpisodeWindows):
            ego_hist = train_source.ego_hist
            nbr_hist = train_source.nbr_hist
            nbr_mask = train_source.nbr_mask
            target = train_source.target
        else:
            raise TypeError("train_source must be a WindowDataset or EpisodeWindows")

        if len(ego_hist) == 0:
            raise ValueError("Cannot fit Normalizer on zero windows")

        ego_f64 = np.asarray(ego_hist, dtype=np.float64)
        ego_mean = ego_f64.mean(axis=(0, 1))
        ego_std = np.maximum(ego_f64.std(axis=(0, 1)), std_floor)

        mask = np.asarray(nbr_mask, dtype=np.bool_)
        real_nbr = np.asarray(nbr_hist, dtype=np.float64)[mask]
        if len(real_nbr) > 0:
            nbr_mean = real_nbr.mean(axis=0)
            nbr_std = np.maximum(real_nbr.std(axis=0), std_floor)
        else:
            nbr_mean = np.zeros(NBR_FEATURE_DIM, dtype=np.float64)
            nbr_std = np.maximum(np.ones(NBR_FEATURE_DIM, dtype=np.float64), std_floor)

        target_f64 = np.asarray(target, dtype=np.float64)
        target_mean = target_f64.mean(axis=(0, 1))
        target_std = np.maximum(target_f64.std(axis=(0, 1)), std_floor)

        return cls(
            ego_mean=ego_mean,
            ego_std=ego_std,
            nbr_mean=nbr_mean,
            nbr_std=nbr_std,
            target_mean=target_mean,
            target_std=target_std,
            std_floor=float(std_floor),
            data_version=str(data_version),
            split_file_sha256=str(split_file_sha256),
        )

    def normalize_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize ``ego_hist``, ``nbr_hist`` (zeroing padded slots), and optional ``target``."""
        out = dict(batch)
        ego = batch["ego_hist"]
        nbr = batch["nbr_hist"]
        mask = batch["nbr_mask"]

        if isinstance(ego, torch.Tensor):
            ego_m = torch.as_tensor(self.ego_mean, dtype=ego.dtype, device=ego.device)
            ego_s = torch.as_tensor(self.ego_std, dtype=ego.dtype, device=ego.device)
            out["ego_hist"] = (ego - ego_m) / ego_s

            nbr_m = torch.as_tensor(self.nbr_mean, dtype=nbr.dtype, device=nbr.device)
            nbr_s = torch.as_tensor(self.nbr_std, dtype=nbr.dtype, device=nbr.device)
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=nbr.device)
            nbr_norm = (nbr - nbr_m) / nbr_s
            out["nbr_hist"] = torch.where(
                mask_t.unsqueeze(-1), nbr_norm, torch.zeros_like(nbr_norm)
            )
        else:
            ego_arr = np.asarray(ego, dtype=np.float64)
            out["ego_hist"] = ((ego_arr - self.ego_mean) / self.ego_std).astype(np.float32)

            nbr_arr = np.asarray(nbr, dtype=np.float64)
            mask_arr = np.asarray(mask, dtype=np.bool_)
            nbr_norm_np = (nbr_arr - self.nbr_mean) / self.nbr_std
            out["nbr_hist"] = np.where(mask_arr[..., None], nbr_norm_np, 0.0).astype(np.float32)

        if "target" in batch:
            out["target"] = self.normalize_target(batch["target"])
        return out

    def normalize_target(self, target: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        """Normalize ``(..., 2)`` target waypoints from metres into zero-mean/unit-std space."""
        if isinstance(target, torch.Tensor):
            mean = torch.as_tensor(self.target_mean, dtype=target.dtype, device=target.device)
            std = torch.as_tensor(self.target_std, dtype=target.dtype, device=target.device)
            return (target - mean) / std
        arr = np.asarray(target, dtype=np.float64)
        return ((arr - self.target_mean) / self.target_std).astype(np.float32)

    def denormalize_target(self, target: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        """Convert normalized ``(..., 2)`` waypoint predictions back to metres."""
        if isinstance(target, torch.Tensor):
            mean = torch.as_tensor(self.target_mean, dtype=target.dtype, device=target.device)
            std = torch.as_tensor(self.target_std, dtype=target.dtype, device=target.device)
            return target * std + mean
        arr = np.asarray(target, dtype=np.float64)
        return (arr * self.target_std + self.target_mean).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalizer statistics and provenance to a JSON-compatible dictionary."""
        return {
            "data_version": self.data_version,
            "split_file_sha256": self.split_file_sha256,
            "std_floor": self.std_floor,
            "ego": {"mean": self.ego_mean.tolist(), "std": self.ego_std.tolist()},
            "nbr": {"mean": self.nbr_mean.tolist(), "std": self.nbr_std.tolist()},
            "target": {"mean": self.target_mean.tolist(), "std": self.target_std.tolist()},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Normalizer":
        """Reconstruct a ``Normalizer`` from a dictionary created by ``to_dict``."""
        return cls(
            ego_mean=np.asarray(payload["ego"]["mean"], dtype=np.float64),
            ego_std=np.asarray(payload["ego"]["std"], dtype=np.float64),
            nbr_mean=np.asarray(payload["nbr"]["mean"], dtype=np.float64),
            nbr_std=np.asarray(payload["nbr"]["std"], dtype=np.float64),
            target_mean=np.asarray(payload["target"]["mean"], dtype=np.float64),
            target_std=np.asarray(payload["target"]["std"], dtype=np.float64),
            std_floor=float(payload["std_floor"]),
            data_version=str(payload.get("data_version", "")),
            split_file_sha256=str(payload.get("split_file_sha256", "")),
        )

    def save(self, path: str | Path) -> Path:
        """Save normalizer parameters and provenance metadata as UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        """Load a ``Normalizer`` from a JSON file written by ``save``."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_dict(raw)


def _concatenate_episode_windows(windows_list: Sequence[EpisodeWindows]) -> EpisodeWindows:
    if not windows_list:
        raise ValueError("Cannot build WindowDataset from zero episodes")
    return EpisodeWindows(
        ego_hist=np.concatenate([w.ego_hist for w in windows_list], axis=0),
        nbr_hist=np.concatenate([w.nbr_hist for w in windows_list], axis=0),
        nbr_mask=np.concatenate([w.nbr_mask for w in windows_list], axis=0),
        target=np.concatenate([w.target for w in windows_list], axis=0),
        episode_id=np.concatenate([w.episode_id for w in windows_list], axis=0),
        t=np.concatenate([w.t for w in windows_list], axis=0),
        timestamp=np.concatenate([w.timestamp for w in windows_list], axis=0),
    )


class WindowDataset(Dataset[dict[str, Any]]):
    """In-memory PyTorch Dataset yielding ``TENSOR_CONTRACT.md`` window samples."""

    def __init__(
        self,
        episodes: Sequence[Mapping[str, np.ndarray] | tuple[EpisodeId, Mapping[str, np.ndarray]]],
        *,
        history_frames: int = 5,
        prediction_steps: int = 10,
        max_neighbors: int | None = None,
        normalizer: Normalizer | None = None,
        include_ego_speed: bool = False,
    ) -> None:
        if not episodes:
            raise ValueError("episodes must not be empty")

        per_episode: list[EpisodeWindows] = []
        anchor_speeds: list[np.ndarray] = []
        # Store each frame once and slice histories at their existing window anchors.
        self._pixel_frames: dict[int, np.ndarray] = {}
        self._vision_frames: dict[int, np.ndarray] = {}
        for idx, item in enumerate(episodes):
            if isinstance(item, tuple) and len(item) == 2:
                ep_id, ep_arrays = item
            elif isinstance(item, Mapping):
                ep_id, ep_arrays = idx, item
            else:
                raise TypeError("Each episode must be an arrays mapping or (episode_id, arrays)")
            if "pixels" in ep_arrays:
                self._pixel_frames[parse_episode_int_id(ep_id)] = _episode_pixels(ep_arrays)
            if "vision_features" in ep_arrays:
                features = ep_arrays["vision_features"]
                if features.ndim != 2 or len(features) != len(ep_arrays["ego"]):
                    raise ValueError(f"Vision embeddings do not align with episode {ep_id}")
                self._vision_frames[parse_episode_int_id(ep_id)] = features
            windows = build_episode_windows(
                ep_arrays,
                episode_id=ep_id,
                history_frames=history_frames,
                prediction_steps=prediction_steps,
                max_neighbors=max_neighbors,
            )
            per_episode.append(windows)
            if include_ego_speed:
                anchor_speeds.append(ep_arrays["ego"][windows.t, EGO_SPEED_INDEX])
        if self._pixel_frames and len(self._pixel_frames) != len(per_episode):
            raise ValueError("Pixel windows require pixel frames and a unique ID for each episode")
        if self._vision_frames and len(self._vision_frames) != len(per_episode):
            raise ValueError("Vision windows require embeddings and a unique ID for each episode")

        self.history_frames = history_frames
        self.prediction_steps = prediction_steps
        self.raw_windows = _concatenate_episode_windows(per_episode)
        self.ego_speeds = (
            torch.from_numpy(np.concatenate(anchor_speeds, dtype=np.float32)[:, None])
            if include_ego_speed
            else None
        )
        self.max_neighbors = int(self.raw_windows.nbr_hist.shape[2])
        self.normalizer: Normalizer | None = None
        self._set_tensors(normalizer)

    def _set_tensors(self, normalizer: Normalizer | None) -> None:
        self.normalizer = normalizer
        if normalizer is None:
            ego_arr = self.raw_windows.ego_hist
            nbr_arr = self.raw_windows.nbr_hist
            target_arr = self.raw_windows.target
        else:
            normed = normalizer.normalize_batch(
                {
                    "ego_hist": self.raw_windows.ego_hist,
                    "nbr_hist": self.raw_windows.nbr_hist,
                    "nbr_mask": self.raw_windows.nbr_mask,
                    "target": self.raw_windows.target,
                }
            )
            ego_arr = normed["ego_hist"]
            nbr_arr = normed["nbr_hist"]
            target_arr = normed["target"]

        self._ego_tensor = torch.from_numpy(np.ascontiguousarray(ego_arr, dtype=np.float32))
        self._nbr_tensor = torch.from_numpy(np.ascontiguousarray(nbr_arr, dtype=np.float32))
        self._mask_tensor = torch.from_numpy(np.ascontiguousarray(self.raw_windows.nbr_mask))
        self._target_tensor = torch.from_numpy(np.ascontiguousarray(target_arr, dtype=np.float32))
        self._episode_id_tensor = torch.from_numpy(self.raw_windows.episode_id)
        self._t_tensor = torch.from_numpy(self.raw_windows.t)
        self._timestamp_tensor = torch.from_numpy(self.raw_windows.timestamp)

    def with_normalizer(self, normalizer: Normalizer | None) -> "WindowDataset":
        """Attach or replace ``normalizer`` in-place and refresh precomputed tensors."""
        self._set_tensors(normalizer)
        return self

    @classmethod
    def from_split(
        cls,
        dataset_dir: str | Path,
        episode_ids: Sequence[EpisodeId],
        *,
        history_frames: int = 5,
        prediction_steps: int = 10,
        max_neighbors: int | None = None,
        normalizer: Normalizer | None = None,
        load_pixels: bool = True,
        include_ego_speed: bool = False,
        vision_cache: Path | None = None,
    ) -> "WindowDataset":
        """Load kept ``.npz`` files for ``episode_ids`` from ``dataset_dir``."""
        base_dir = Path(dataset_dir)
        episodes = []
        cache = np.load(vision_cache, allow_pickle=False) if vision_cache else nullcontext()
        with cache as archive:
            for ep_id in episode_ids:
                arrays = load_episode_npz(
                    episode_file(base_dir, ep_id), load_pixels=load_pixels and archive is None
                )
                if archive is not None:
                    arrays["vision_features"] = archive[str(parse_episode_int_id(ep_id))]
                episodes.append((ep_id, arrays))
        return cls(
            episodes,
            history_frames=history_frames,
            prediction_steps=prediction_steps,
            max_neighbors=max_neighbors,
            normalizer=normalizer,
            include_ego_speed=include_ego_speed,
        )

    @property
    def episode_ids_set(self) -> set[int]:
        """Set of distinct integer ``episode_id``s across all windows in this dataset."""
        return {int(x) for x in np.unique(self.raw_windows.episode_id)}

    def get_unnormalized(self, index: int) -> dict[str, Any]:
        """Return the unnormalized ego-frame sample at ``index`` (in physical units)."""
        return {
            "ego_hist": torch.from_numpy(self.raw_windows.ego_hist[index]),
            "nbr_hist": torch.from_numpy(self.raw_windows.nbr_hist[index]),
            "nbr_mask": self._mask_tensor[index],
            "target": torch.from_numpy(self.raw_windows.target[index]),
            **self._observation_extras(index),
            "meta": {
                "episode_id": self._episode_id_tensor[index],
                "t": self._t_tensor[index],
                "timestamp": self._timestamp_tensor[index],
            },
        }

    def __len__(self) -> int:
        return int(self._ego_tensor.shape[0])

    def _observation_extras(self, index: int) -> dict[str, torch.Tensor]:
        extras = {}
        if self._pixel_frames:
            frames = self._pixel_frames[int(self.raw_windows.episode_id[index])]
            history = build_pixel_history(
                frames, t=self.raw_windows.t[index], history_frames=self.history_frames
            )
            extras["pixels"] = torch.from_numpy(history)
        if self._vision_frames:
            frames = self._vision_frames[int(self.raw_windows.episode_id[index])]
            anchor = self.raw_windows.t[index]
            extras["vision_features"] = torch.from_numpy(
                frames[anchor - self.history_frames + 1 : anchor + 1]
            )
        if self.ego_speeds is not None:
            extras["ego_speed"] = self.ego_speeds[index]
        return extras

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "ego_hist": self._ego_tensor[index],
            "nbr_hist": self._nbr_tensor[index],
            "nbr_mask": self._mask_tensor[index],
            "target": self._target_tensor[index],
            **self._observation_extras(index),
            "meta": {
                "episode_id": self._episode_id_tensor[index],
                "t": self._t_tensor[index],
                "timestamp": self._timestamp_tensor[index],
            },
        }


def assert_window_splits_disjoint(datasets: Mapping[str, WindowDataset]) -> None:
    """Verify no episode ID appears in windows of more than one split."""
    names = list(datasets.keys())
    for i, first in enumerate(names):
        first_ids = datasets[first].episode_ids_set
        for second in names[i + 1 :]:
            overlap = first_ids & datasets[second].episode_ids_set
            if overlap:
                overlap_list = sorted(overlap)
                raise ValueError(
                    f"Window-level episode leakage between {first!r} and {second!r}: {overlap_list}"
                )


def build_splits_and_normalizer(
    config: Config,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Create ``split.json`` and ``normalizer.json`` under ``datasets/<version>/splits/``."""
    root = Path(data_root) if data_root is not None else resolve_data_root()
    version = str(config["data"]["version"])
    max_neighbors = int(config["data"]["neighbors"])
    history_frames = int(config["sequence"]["history_frames"])
    prediction_steps = int(config["sequence"]["prediction_steps"])

    ds_cfg = config["dataset"]
    fractions = tuple(float(x) for x in ds_cfg["fractions"])
    split_seed = int(ds_cfg["split_seed"])
    std_floor = float(ds_cfg["std_floor"])

    dataset_dir = root / "datasets" / version
    metadata = load_dataset_metadata(dataset_dir)
    kept = kept_episode_entries(metadata)
    episode_ids = [entry["episode_id"] for entry in kept]

    reference_version = ds_cfg.get("preserve_splits_from")
    reference_path = (
        root / "datasets" / reference_version / "splits" / "split.json"
        if reference_version is not None
        else None
    )
    split = split_episodes(
        episode_ids,
        fractions=fractions,
        seed=split_seed,
        preserve=load_split(reference_path) if reference_path is not None else None,
    )
    assert_episode_files_disjoint(dataset_dir, split)

    splits_dir = dataset_dir / "splits"
    reference_sha256 = compute_file_sha256(reference_path) if reference_path is not None else None
    split_path = save_split(
        split,
        splits_dir / "split.json",
        preserve_splits_from=reference_version,
        reference_split_sha256=reference_sha256,
    )
    split_sha256 = compute_file_sha256(split_path)

    datasets = {
        name: WindowDataset.from_split(
            dataset_dir,
            split[name],
            history_frames=history_frames,
            prediction_steps=prediction_steps,
            max_neighbors=max_neighbors,
            normalizer=None,
            load_pixels=False,
        )
        for name in SPLIT_NAMES
    }
    assert_window_splits_disjoint(datasets)

    normalizer = Normalizer.fit(
        datasets["train"],
        std_floor=std_floor,
        data_version=version,
        split_file_sha256=split_sha256,
    )
    normalizer_path = normalizer.save(splits_dir / "normalizer.json")

    episode_counts = {name: len(split[name]) for name in SPLIT_NAMES}
    window_counts = {name: len(datasets[name]) for name in SPLIT_NAMES}
    return {
        "data_version": version,
        "dataset_dir": str(dataset_dir),
        "split_path": str(split_path),
        "normalizer_path": str(normalizer_path),
        "split_file_sha256": split_sha256,
        "episode_counts": episode_counts,
        "window_counts": window_counts,
        "total_episodes": sum(episode_counts.values()),
        "total_windows": sum(window_counts.values()),
        **(
            {"preserve_splits_from": reference_version, "reference_split_sha256": reference_sha256}
            if reference_sha256 is not None
            else {}
        ),
    }


def make_dataloaders(
    config: Config | str | Path,
    *,
    data_root: str | Path | None = None,
    normalize: bool = True,
) -> dict[str, DataLoader[dict[str, Any]]]:
    """Build deterministic ``train``, ``val``, and ``test`` PyTorch DataLoaders."""
    cfg = load_dataset_config(config) if isinstance(config, (str, Path)) else config
    root = Path(data_root) if data_root is not None else resolve_data_root()

    version = str(cfg["data"]["version"])
    max_neighbors = int(cfg["data"]["neighbors"])
    history_frames = int(cfg["sequence"]["history_frames"])
    prediction_steps = int(cfg["sequence"]["prediction_steps"])

    ds_cfg = cfg.get("dataset", {})
    batch_size = int(ds_cfg.get("batch_size", 64))
    loader_seed = int(ds_cfg.get("loader_seed", cfg.get("seed", 0)))
    observation = cfg.get("env", {}).get("config", {}).get("observation", {})
    model_type = cfg.get("model", {}).get("type")
    load_pixels = (
        observation.get("type") == "GrayscaleObservation" or model_type in PIXEL_POLICY_TYPES
    )
    bind_embedding_caches(cfg, root)
    vision_cache = (
        cache_path(cfg, root, "vision")
        if cfg.get("model", {}).get("vision_embedding_dim")
        else None
    )

    dataset_dir = root / "datasets" / version
    splits_dir = dataset_dir / "splits"
    split_path = splits_dir / "split.json"
    norm_path = splits_dir / "normalizer.json"

    split = load_split(split_path, dataset_dir=dataset_dir)
    split_sha256 = compute_file_sha256(split_path)

    normalizer: Normalizer | None = None
    if normalize:
        normalizer = Normalizer.load(norm_path)
        if normalizer.data_version != version:
            raise ValueError(
                f"Normalizer version {normalizer.data_version!r} != config version {version!r}"
            )
        if normalizer.split_file_sha256 != split_sha256:
            raise ValueError("Normalizer split_file_sha256 does not match split.json on disk")

    datasets = {
        name: WindowDataset.from_split(
            dataset_dir,
            split[name],
            history_frames=history_frames,
            prediction_steps=prediction_steps,
            max_neighbors=max_neighbors,
            normalizer=normalizer,
            load_pixels=load_pixels,
            include_ego_speed=model_type == PIXEL_SPEED_POLICY,
            vision_cache=vision_cache,
        )
        for name in SPLIT_NAMES
    }
    assert_window_splits_disjoint(datasets)

    train_generator = torch.Generator()
    train_generator.manual_seed(loader_seed)
    sampler = None
    if cfg.get("model", {}).get("language", False):
        language_dir = dataset_dir / "language"
        tokenizer, language_config = load_language_artifacts(language_dir, cfg, split_sha256)
        features = load_text_features(cfg, root)
        datasets = {
            name: LanguageWindowDataset(
                dataset,
                language_dir / f"{name}.npz",
                tokenizer,
                language_config,
                split=name,
                seed=loader_seed,
                instruction_dropout=cfg["language"].get("instruction_dropout", 0.0),
                text_features=features,
            )
            for name, dataset in datasets.items()
        }
        sampler = datasets["train"].sampler(cfg["language"]["class_sampling_power"], loader_seed)

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            generator=train_generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
        ),
    }
