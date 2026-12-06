import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hwil.config import resolve_data_root
from hwil.dataset import (
    Normalizer,
    WindowDataset,
    assert_no_temporal_leakage,
    assert_window_splits_disjoint,
    build_episode_windows,
    build_splits_and_normalizer,
    build_window,
    load_dataset_config,
    make_dataloaders,
)
from hwil.transforms import ego_to_world, heading_ego_to_world, vectors_ego_to_world

DATASET_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "dataset_v1.yaml"


def _make_straight_episode(
    num_frames: int = 25,
    num_neighbors: int = 8,
    speed: float = 20.0,
    dt: float = 0.2,
    x0: float = 50.0,
    y0: float = 4.0,
) -> dict[str, np.ndarray]:
    steps = np.arange(num_frames, dtype=np.float64)
    timestamps = (steps + 1.0) * dt
    ego = np.zeros((num_frames, 6), dtype=np.float32)
    ego[:, 0] = (x0 + steps * speed * dt).astype(np.float32)
    ego[:, 1] = y0
    ego[:, 2] = 0.0
    ego[:, 3] = speed
    ego[:, 4] = speed
    ego[:, 5] = 0.0

    neighbors = np.zeros((num_frames, num_neighbors, 5), dtype=np.float32)
    neighbor_mask = np.zeros((num_frames, num_neighbors), dtype=np.bool_)
    # Populate first 3 neighbor slots with deterministic moving vehicles; slots 3..M-1 padded.
    for slot, (dx, dy, h_rel, nbr_speed) in enumerate(
        [(18.0, 0.0, 0.0, 22.0), (-12.0, 4.0, 0.08, 19.0), (8.0, -4.0, -0.05, 24.0)]
    ):
        if slot >= num_neighbors:
            break
        vx = nbr_speed * np.cos(h_rel)
        vy = nbr_speed * np.sin(h_rel)
        neighbors[:, slot, 0] = (x0 + dx + steps * vx * dt).astype(np.float32)
        neighbors[:, slot, 1] = (y0 + dy + steps * vy * dt).astype(np.float32)
        neighbors[:, slot, 2] = h_rel
        neighbors[:, slot, 3] = vx
        neighbors[:, slot, 4] = vy
        neighbor_mask[:, slot] = True

    return {
        "t": timestamps,
        "step": np.arange(1, num_frames + 1, dtype=np.int32),
        "ego": ego,
        "neighbors": neighbors,
        "neighbor_mask": neighbor_mask,
    }


def _rigid_transform_episode(
    episode: dict[str, np.ndarray],
    translation_xy: tuple[float, float],
    rotation_rad: float,
) -> dict[str, np.ndarray]:
    ego = episode["ego"].copy()
    neighbors = episode["neighbors"].copy()
    mask = episode["neighbor_mask"].copy()

    origin = np.asarray(translation_xy, dtype=np.float64)
    ego_xy = ego_to_world(ego[:, 0:2], origin, rotation_rad)
    ego_h = heading_ego_to_world(ego[:, 2], rotation_rad)
    ego_vel = vectors_ego_to_world(ego[:, 4:6], rotation_rad)
    ego[:, 0:2] = ego_xy.astype(np.float32)
    ego[:, 2] = ego_h.astype(np.float32)
    ego[:, 4:6] = ego_vel.astype(np.float32)

    nbr_xy = ego_to_world(neighbors[..., 0:2], origin, rotation_rad)
    nbr_h = heading_ego_to_world(neighbors[..., 2], rotation_rad)
    nbr_vel = vectors_ego_to_world(neighbors[..., 3:5], rotation_rad)
    neighbors[..., 0:2] = np.where(mask[..., None], nbr_xy, 0.0).astype(np.float32)
    neighbors[..., 2] = np.where(mask, nbr_h, 0.0).astype(np.float32)
    neighbors[..., 3:5] = np.where(mask[..., None], nbr_vel, 0.0).astype(np.float32)

    return {
        **episode,
        "ego": ego,
        "neighbors": neighbors,
        "neighbor_mask": mask,
    }


def test_contract_shapes_dtypes_and_straight_line_targets():
    speed, dt = 20.0, 0.2
    ep = _make_straight_episode(num_frames=25, num_neighbors=8, speed=speed, dt=dt)
    ds = WindowDataset([("episode_000007", ep)], history_frames=5, prediction_steps=10)

    # T=25, K=5, N=10 -> t in 4..14 -> 11 windows.
    assert len(ds) == 11
    sample = ds[0]

    assert set(sample.keys()) == {"ego_hist", "nbr_hist", "nbr_mask", "target", "meta"}
    assert sample["ego_hist"].shape == (5, 6)
    assert sample["ego_hist"].dtype == torch.float32
    assert sample["nbr_hist"].shape == (5, 8, 6)
    assert sample["nbr_hist"].dtype == torch.float32
    assert sample["nbr_mask"].shape == (5, 8)
    assert sample["nbr_mask"].dtype == torch.bool
    assert sample["target"].shape == (10, 2)
    assert sample["target"].dtype == torch.float32

    meta = sample["meta"]
    assert set(meta.keys()) == {"episode_id", "t", "timestamp"}
    assert meta["episode_id"].dtype == torch.int64 and int(meta["episode_id"]) == 7
    assert meta["t"].dtype == torch.int64 and int(meta["t"]) == 4
    assert meta["timestamp"].dtype == torch.float64
    assert np.isclose(float(meta["timestamp"]), 1.0)

    # Padded slots must be exact zeros.
    assert torch.all(sample["nbr_hist"][~sample["nbr_mask"]] == 0.0)

    # Straight-line targets: (v * dt * i, 0) for i = 1..10.
    expected_targets = np.stack(
        [speed * dt * np.arange(1, 11, dtype=np.float32), np.zeros(10, dtype=np.float32)],
        axis=-1,
    )
    np.testing.assert_allclose(sample["target"].numpy(), expected_targets, rtol=0.0, atol=1e-5)

    # Straight-line ego history: (-v * dt * (4 - k), 0, 1, 0, v, 0) for k = 0..4.
    expected_hist_x = -speed * dt * np.arange(4, -1, -1, dtype=np.float32)
    np.testing.assert_allclose(sample["ego_hist"][:, 0].numpy(), expected_hist_x, atol=1e-5)
    np.testing.assert_allclose(sample["ego_hist"][:, 1].numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(sample["ego_hist"][:, 2].numpy(), 1.0, atol=1e-6)
    np.testing.assert_allclose(sample["ego_hist"][:, 3].numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(sample["ego_hist"][:, 4].numpy(), speed, atol=1e-5)
    np.testing.assert_allclose(sample["ego_hist"][:, 5].numpy(), 0.0, atol=1e-6)


def test_rotation_and_translation_invariance_of_ego_frame_samples():
    base_ep = _make_straight_episode(num_frames=22, num_neighbors=8, speed=23.5, dt=0.2)
    transformed_ep = _rigid_transform_episode(
        base_ep, translation_xy=(-340.0, 115.0), rotation_rad=-2.35
    )

    base_ds = WindowDataset([base_ep], history_frames=5, prediction_steps=10)
    rot_ds = WindowDataset([transformed_ep], history_frames=5, prediction_steps=10)

    assert len(base_ds) == len(rot_ds)
    for idx in range(len(base_ds)):
        s_base = base_ds[idx]
        s_rot = rot_ds[idx]
        assert torch.equal(s_base["nbr_mask"], s_rot["nbr_mask"])
        np.testing.assert_allclose(
            s_rot["ego_hist"].numpy(), s_base["ego_hist"].numpy(), rtol=0.0, atol=1e-4
        )
        np.testing.assert_allclose(
            s_rot["nbr_hist"].numpy(), s_base["nbr_hist"].numpy(), rtol=0.0, atol=1e-4
        )
        np.testing.assert_allclose(
            s_rot["target"].numpy(), s_base["target"].numpy(), rtol=0.0, atol=1e-4
        )


def test_temporal_leakage_guard_and_future_poison_isolation():
    clean = _make_straight_episode(num_frames=25, num_neighbors=8)
    poisoned = {k: v.copy() for k, v in clean.items()}

    # Poison every frame strictly after t_anchor = 8 with NaNs and huge numbers.
    t_anchor = 8
    poisoned["ego"][t_anchor + 1 :] = np.nan
    poisoned["neighbors"][t_anchor + 1 :, :2] = 1.0e30
    poisoned["neighbors"][t_anchor + 1 :, 2:] = np.nan

    clean_win = build_window(clean, t=t_anchor, history_frames=5, prediction_steps=10)
    poison_win = build_window(poisoned, t=t_anchor, history_frames=5, prediction_steps=10)

    assert np.isfinite(poison_win["ego_hist"]).all()
    assert np.isfinite(poison_win["nbr_hist"]).all()
    np.testing.assert_array_equal(poison_win["ego_hist"], clean_win["ego_hist"])
    np.testing.assert_array_equal(poison_win["nbr_hist"], clean_win["nbr_hist"])
    np.testing.assert_array_equal(poison_win["nbr_mask"], clean_win["nbr_mask"])
    assert np.isnan(poison_win["target"]).all()

    # Batch builder across whole episode also keeps inputs clean for all windows with t <= t_anchor.
    all_clean = build_episode_windows(clean, history_frames=5, prediction_steps=10)
    all_poison = build_episode_windows(poisoned, history_frames=5, prediction_steps=10)
    valid_mask = all_poison.t <= t_anchor
    assert valid_mask.any()
    np.testing.assert_array_equal(all_poison.ego_hist[valid_mask], all_clean.ego_hist[valid_mask])
    np.testing.assert_array_equal(all_poison.nbr_hist[valid_mask], all_clean.nbr_hist[valid_mask])

    # Poisoning frames strictly beyond t + N leaves even target at t untouched.
    beyond_horizon = {k: v.copy() for k, v in clean.items()}
    beyond_horizon["ego"][15:] = np.nan  # For t=4, targets use 5..14.
    beyond_horizon["neighbors"][15:] = np.nan
    win_t4 = build_window(beyond_horizon, t=4, history_frames=5, prediction_steps=10)
    clean_t4 = build_window(clean, t=4, history_frames=5, prediction_steps=10)
    np.testing.assert_array_equal(win_t4["target"], clean_t4["target"])

    # Direct index guard rejects leaking history or overlapping target indices.
    t_idx = np.array([4, 5], dtype=np.int64)
    bad_hist = np.array([[0, 1, 2, 3, 5], [1, 2, 3, 4, 5]], dtype=np.int64)
    good_target = np.arange(1, 11, dtype=np.int64)[None, :] + t_idx[:, None]
    with pytest.raises(ValueError, match="leakage"):
        assert_no_temporal_leakage(t_idx, bad_hist, good_target, num_frames=20)

    good_hist = np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=np.int64)
    bad_target = good_target.copy()
    bad_target[0, 0] = 4
    with pytest.raises(ValueError, match="Target indices"):
        assert_no_temporal_leakage(t_idx, good_hist, bad_target, num_frames=20)


def test_normalizer_fits_train_only_ignores_padded_neighbors_and_round_trips(tmp_path):
    v1_dir = tmp_path / "datasets" / "v1"
    v1_dir.mkdir(parents=True)
    episodes_meta = []
    for seed in range(10):
        ep_id = f"episode_{seed:06d}"
        ep_arrays = _make_straight_episode(
            num_frames=20, speed=18.0 + seed, y0=float(seed % 3) * 4.0
        )
        np.savez_compressed(v1_dir / f"{ep_id}.npz", **ep_arrays)
        episodes_meta.append(
            {
                "episode_id": ep_id,
                "seed": seed,
                "num_frames": 20,
                "crashed": False,
                "drop_reason": None,
                "file": f"{ep_id}.npz",
            }
        )
    (v1_dir / "metadata.json").write_text(
        json.dumps({"version": "v1", "episodes": episodes_meta}), encoding="utf-8"
    )

    cfg = load_dataset_config(DATASET_CONFIG)
    cfg["dataset"]["std_floor"] = 0.05
    summary_1 = build_splits_and_normalizer(cfg, data_root=tmp_path)
    norm_1 = Normalizer.load(summary_1["normalizer_path"])
    split_data = json.loads(Path(summary_1["split_path"]).read_text(encoding="utf-8"))

    # Mutating every val and test episode on disk must leave train-fitted stats unchanged.
    for split_name in ("val", "test"):
        for ep_id in split_data[split_name]:
            mutated = _make_straight_episode(num_frames=20, speed=999.0, x0=-50_000.0, y0=8_000.0)
            np.savez_compressed(v1_dir / f"{ep_id}.npz", **mutated)

    summary_2 = build_splits_and_normalizer(cfg, data_root=tmp_path)
    norm_2 = Normalizer.load(summary_2["normalizer_path"])
    for attr in ("ego_mean", "ego_std", "nbr_mean", "nbr_std", "target_mean", "target_std"):
        np.testing.assert_array_equal(getattr(norm_1, attr), getattr(norm_2, attr))

    # Zero-variance features (e.g. lateral target y = 0) are clamped to std_floor.
    assert norm_1.target_std[1] == pytest.approx(0.05)

    # Normalizing a batch keeps padded neighbor slots at exact 0 and target round-trips.
    train_ep_a = _make_straight_episode(num_frames=20, speed=18.0, y0=0.0)
    train_ep_b = _make_straight_episode(num_frames=20, speed=24.0, y0=4.0)
    train_ds = WindowDataset([("ep_0", train_ep_a), ("ep_1", train_ep_b)])
    norm_train_ds = WindowDataset([("ep_0", train_ep_a), ("ep_1", train_ep_b)], normalizer=norm_1)
    loader = torch.utils.data.DataLoader(norm_train_ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    assert batch["ego_hist"].shape == (4, 5, 6)
    assert batch["nbr_hist"].shape == (4, 5, 8, 6)
    assert batch["target"].shape == (4, 10, 2)
    assert torch.all(batch["nbr_hist"][~batch["nbr_mask"]] == 0.0)

    raw_targets = torch.stack([train_ds[i]["target"] for i in range(4)], dim=0)
    recovered_targets = norm_1.denormalize_target(batch["target"])
    np.testing.assert_allclose(recovered_targets.numpy(), raw_targets.numpy(), atol=1e-4)

    # JSON save/load round-trip preserves provenance and statistics.
    norm_path = norm_1.save(tmp_path / "copy_normalizer.json")
    loaded_norm = Normalizer.load(norm_path)
    assert loaded_norm.data_version == "v1"
    assert loaded_norm.split_file_sha256 == summary_1["split_file_sha256"]
    assert loaded_norm.std_floor == pytest.approx(0.05)
    np.testing.assert_allclose(loaded_norm.ego_mean, norm_1.ego_mean)
    np.testing.assert_allclose(loaded_norm.nbr_std, norm_1.nbr_std)


def test_window_level_split_disjointness_and_deterministic_dataloaders(tmp_path):
    version_dir = tmp_path / "datasets" / "v1"
    version_dir.mkdir(parents=True)

    episodes_meta = []
    for seed in range(20):
        ep_id = f"episode_{seed:06d}"
        ep_arrays = _make_straight_episode(num_frames=18, speed=18.0 + 0.5 * seed)
        np.savez_compressed(version_dir / f"{ep_id}.npz", **ep_arrays)
        episodes_meta.append(
            {
                "episode_id": ep_id,
                "seed": seed,
                "num_frames": 18,
                "crashed": False,
                "drop_reason": None,
                "file": f"{ep_id}.npz",
            }
        )
    (version_dir / "metadata.json").write_text(
        json.dumps({"version": "v1", "episodes": episodes_meta}), encoding="utf-8"
    )

    cfg = load_dataset_config(DATASET_CONFIG)
    cfg["dataset"]["batch_size"] = 8
    summary = build_splits_and_normalizer(cfg, data_root=tmp_path)

    assert summary["episode_counts"] == {"train": 14, "val": 3, "test": 3}
    # Each 18-frame episode yields 18 - 5 - 10 + 1 = 4 windows.
    assert summary["window_counts"] == {"train": 56, "val": 12, "test": 12}

    loaders_a = make_dataloaders(cfg, data_root=tmp_path)
    loaders_b = make_dataloaders(cfg, data_root=tmp_path)

    seen_ep_ids: dict[str, set[int]] = {}
    for split_name in ("train", "val", "test"):
        ids_in_split: set[int] = set()
        for batch_a, batch_b in zip(loaders_a[split_name], loaders_b[split_name], strict=True):
            assert torch.equal(batch_a["meta"]["episode_id"], batch_b["meta"]["episode_id"])
            assert torch.equal(batch_a["meta"]["t"], batch_b["meta"]["t"])
            assert torch.allclose(batch_a["ego_hist"], batch_b["ego_hist"])
            ids_in_split.update(int(x) for x in batch_a["meta"]["episode_id"])
        seen_ep_ids[split_name] = ids_in_split

    assert seen_ep_ids["train"].isdisjoint(seen_ep_ids["val"])
    assert seen_ep_ids["train"].isdisjoint(seen_ep_ids["test"])
    assert seen_ep_ids["val"].isdisjoint(seen_ep_ids["test"])
    assert seen_ep_ids["train"] | seen_ep_ids["val"] | seen_ep_ids["test"] == set(range(20))

    # Direct window-level disjointness check raises if an episode appears in both train and val.
    overlapping_val = WindowDataset.from_split(version_dir, ["episode_000000"])
    overlapping_train = WindowDataset.from_split(version_dir, ["episode_000000", "episode_000001"])
    with pytest.raises(ValueError, match="Window-level episode leakage"):
        assert_window_splits_disjoint({"train": overlapping_train, "val": overlapping_val})


def test_real_v1_dataset_smoke(tmp_path):
    data_root = resolve_data_root()
    v1_dir = data_root / "datasets" / "v1"
    if not (v1_dir / "metadata.json").exists():
        pytest.skip(f"Real dataset v1 not present at {v1_dir}")

    ds = WindowDataset.from_split(
        v1_dir,
        ["episode_000000", "episode_000001"],
        history_frames=5,
        prediction_steps=10,
        max_neighbors=8,
    )
    assert len(ds) == 2 * 136
    sample = ds[0]
    assert sample["ego_hist"].shape == (5, 6)
    assert sample["nbr_hist"].shape == (5, 8, 6)
    assert sample["target"].shape == (10, 2)
    assert torch.isfinite(sample["ego_hist"]).all()
    assert torch.isfinite(sample["nbr_hist"]).all()
    assert torch.isfinite(sample["target"]).all()
    assert torch.all(sample["nbr_hist"][~sample["nbr_mask"]] == 0.0)
