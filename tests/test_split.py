import json

import numpy as np
import pytest

from hwil.split import assert_no_leakage, load_split, save_split, split_episodes


def test_split_episodes_disjoint_exhaustive_and_fractions_on_300_ids():
    episode_ids = [f"episode_{i:06d}" for i in range(300)]
    split = split_episodes(episode_ids, fractions=(0.7, 0.15, 0.15), seed=42)

    assert isinstance(split, dict)
    assert list(split.keys()) == ["train", "val", "test"]
    assert len(split["train"]) == 210
    assert len(split["val"]) == 45
    assert len(split["test"]) == 45

    assert_no_leakage(split)
    assert set(split["train"]).isdisjoint(split["val"])
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["val"]).isdisjoint(split["test"])
    assert set(split["train"]) | set(split["val"]) | set(split["test"]) == set(episode_ids)


@pytest.mark.parametrize(
    "count,expected_sizes",
    [
        (180, (126, 27, 27)),  # Guards against IEEE-754 180 * 0.7 == 125.99999999999999
        (10, (7, 2, 1)),  # Hamilton remainders (0.0, 0.5, 0.5) tie-break train -> val -> test
        (7, (5, 1, 1)),  # Quotas (4.9, 1.05, 1.05) -> largest remainder goes to train
    ],
)
def test_split_rounding_rule(count, expected_sizes):
    ids = list(range(count))
    split = split_episodes(ids, fractions=(0.7, 0.15, 0.15), seed=7)

    sizes = (len(split["train"]), len(split["val"]), len(split["test"]))
    assert sizes == expected_sizes
    assert sum(sizes) == count
    assert set(split["train"]) | set(split["val"]) | set(split["test"]) == set(ids)


def test_split_deterministic_for_same_seed_and_differs_across_seeds():
    ids = [f"episode_{i:06d}" for i in range(300)]

    np.random.seed(1)
    first = split_episodes(ids, seed=123)
    np.random.seed(999)
    second = split_episodes(ids, seed=123)
    different = split_episodes(ids, seed=124)

    assert first == second
    assert first != different


def test_expanded_split_preserves_assignments_and_fills_original_quotas():
    reference = split_episodes(range(264), seed=42)
    larger = split_episodes(range(1000), seed=42, preserve=reference)
    for name, size in zip(reference, (700, 150, 150), strict=True):
        assert len(larger[name]) == size
        assert larger[name][: len(reference[name])] == reference[name]
    assert sorted(larger["train"] + larger["val"] + larger["test"]) == list(range(1000))
    assert larger == split_episodes(range(1000), seed=42, preserve=reference)
    with pytest.raises(ValueError, match="missing"):
        split_episodes(range(1, 1000), seed=42, preserve=reference)
    with pytest.raises(ValueError, match="quota"):
        split_episodes(range(300), fractions=(0.5, 0.25, 0.25), seed=42, preserve=reference)


@pytest.mark.parametrize(
    "bad_split",
    [
        {"train": ["ep_0", "ep_1"], "val": ["ep_1"], "test": ["ep_2"]},
        {"train": ["ep_0"], "val": ["ep_1"], "test": ["ep_0", "ep_2"]},
        {"train": ["ep_0"], "val": ["ep_1", "ep_2"], "test": ["ep_2"]},
        {"train": ["ep_0", "ep_0"], "val": ["ep_1"], "test": ["ep_2"]},
        {"train": ["ep_0"], "val": ["ep_1"]},
    ],
)
def test_assert_no_leakage_raises_on_overlap_duplicates_or_missing_keys(bad_split):
    with pytest.raises(ValueError):
        assert_no_leakage(bad_split)


def test_split_episodes_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="unique"):
        split_episodes(["ep_0", "ep_0", "ep_1"], seed=0)
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_episodes(["ep_0", "ep_1", "ep_2"], fractions=(0.6, 0.2, 0.1), seed=0)
    with pytest.raises(ValueError, match="non-negative"):
        split_episodes(["ep_0", "ep_1", "ep_2"], fractions=(0.8, 0.3, -0.1), seed=0)
    with pytest.raises(ValueError, match="non-negative integer"):
        split_episodes(["ep_0", "ep_1", "ep_2"], seed=-1)
    with pytest.raises(ValueError, match="empty"):
        split_episodes([], seed=0)


def test_save_and_load_split_round_trip_records_seed_and_fractions(tmp_path):
    ids = [f"episode_{i:06d}" for i in range(50)]
    split = split_episodes(ids, fractions=(0.7, 0.15, 0.15), seed=2026)

    out_path = save_split(split, tmp_path / "splits" / "v1_split.json")
    raw = json.loads(out_path.read_text(encoding="utf-8"))

    assert raw["seed"] == 2026
    assert raw["fractions"] == [0.7, 0.15, 0.15]
    assert raw["train"] == split["train"]
    assert raw["val"] == split["val"]
    assert raw["test"] == split["test"]

    loaded = load_split(out_path)
    assert loaded == split
    assert loaded.seed == 2026
    assert loaded.fractions == (0.7, 0.15, 0.15)
    assert loaded.preserve_splits_from is None
    assert loaded.reference_split_sha256 is None

    # Corrupted file on disk with leaked episode must fail on load.
    raw["test"].append(raw["train"][0])
    out_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        load_split(out_path)


def test_split_rejects_mixed_episode_aliases(tmp_path):
    leaked = {"train": [0], "val": [], "test": ["episode_000000"]}
    with pytest.raises(ValueError, match="leakage"):
        save_split(leaked, tmp_path / "split.json")
    with pytest.raises(ValueError, match="unique"):
        split_episodes([0, "episode_000000"])


def test_preserved_split_provenance_survives_copy_and_save(tmp_path):
    split = split_episodes(range(10), seed=42)
    path = tmp_path / "v2.json"
    digest = "ab" * 32
    save_split(split, path, preserve_splits_from="v1", reference_split_sha256=digest)
    original = load_split(path)
    copy_path = save_split(original.copy(), tmp_path / "v2-copy.json")

    assert copy_path.read_bytes() == path.read_bytes()
    assert original.preserve_splits_from == "v1"
    assert original.reference_split_sha256 == digest
    with pytest.raises(ValueError, match="Preserved split provenance"):
        save_split(split, path, preserve_splits_from="v1")


def test_load_split_rejects_different_ids_for_same_file(tmp_path):
    original = tmp_path / "episode_000000.npz"
    original.touch()
    (tmp_path / "episode_000001.npz").hardlink_to(original)
    path = save_split({"train": [0], "val": [], "test": [1]}, tmp_path / "split.json")

    with pytest.raises(ValueError, match="file leakage"):
        load_split(path, dataset_dir=tmp_path)
