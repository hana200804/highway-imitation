import json
from types import SimpleNamespace

import numpy as np

from hwil.dataset import compute_file_sha256
from scripts import bench_latency


def test_replay_provenance_keeps_the_full_string_episode_id(tmp_path, monkeypatch):
    directory = tmp_path / "datasets" / "v1"
    episode_id = "batch1/episode_000007"
    episode_path = directory / f"{episode_id}.npz"
    episode_path.parent.mkdir(parents=True)
    np.savez(
        episode_path, **dict.fromkeys(("t", "ego", "neighbors", "neighbor_mask"), np.arange(2))
    )
    split_path = directory / "splits" / "split.json"
    split_path.parent.mkdir()
    split = {
        "seed": 42,
        "fractions": [0.7, 0.15, 0.15],
        "train": [1],
        "val": [2],
        "test": [episode_id],
    }
    split_path.write_text(json.dumps(split), encoding="utf-8")
    monkeypatch.setattr(bench_latency.WindowDataset, "from_split", lambda *args, **kwargs: [])
    predictor = SimpleNamespace(
        manifest={"data_version": "v1", "split_file_sha256": compute_file_sha256(split_path)},
        history_frames=1,
        prediction_steps=1,
        max_neighbors=8,
        normalizer=None,
        config={"dataset": {"batch_size": 1}},
        predict=lambda history, *, now: SimpleNamespace(accepted=True),
    )

    _, _, replay = bench_latency.load_test_data(predictor, tmp_path)

    assert replay["replay_episode"] == episode_id
