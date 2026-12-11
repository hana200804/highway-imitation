"""Stubbed unit tests for frozen pretrained caches, training metrics, and gates."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from hwil.config import load_config
from hwil.dataset import compute_file_sha256
from hwil.language import ABLATIONS
from hwil.pretrained import bind_embedding_caches, cache_path, cache_source, load_text_features
from hwil.split import save_split
from scripts import cache_pretrained, report_pretrained
from scripts import train as train_script

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _tiny_dataset(root: Path, version: str = "v-tiny") -> tuple[Path, dict]:
    dataset_dir = root / "datasets" / version
    dataset_dir.mkdir(parents=True, exist_ok=True)
    split = {"train": [0], "val": [1], "test": [2]}
    save_split(split, dataset_dir / "splits" / "split.json")
    (dataset_dir / "metadata.json").write_text(
        json.dumps({"episodes": [{"episode_id": i, "seed": i} for i in (0, 1, 2)]}),
        encoding="utf-8",
    )
    for ep_id in (0, 1, 2):
        np.savez(
            dataset_dir / f"episode_{ep_id:06d}.npz",
            pixels=np.full((3, 8, 4), ep_id + 1, dtype=np.uint8),
        )
    language_dir = dataset_dir / "language"
    language_dir.mkdir(parents=True, exist_ok=True)
    paraphrases = {
        "train": {"KEEP_LANE": ["stay"], "LANE_LEFT": ["left"]},
        "held_out": {"KEEP_LANE": ["hold"], "LANE_LEFT": ["shift left"]},
    }
    (language_dir / "config.yaml").write_text(
        yaml.safe_dump({"config": {"paraphrases": paraphrases}}),
        encoding="utf-8",
    )
    config = {
        "data": {"version": version},
        "model": {"vision_embedding_dim": 4, "text_embedding_dim": 3},
        "language": {"canonicalize_instructions": False},
        "pretrained": {
            "model_id": "stub/siglip",
            "revision": "rev123",
            "precision": "float16",
            "batch_size": 2,
        },
    }
    return dataset_dir, config


def test_cache_path_includes_precision_in_filename(tmp_path):
    _, config = _tiny_dataset(tmp_path)
    assert cache_path(config, tmp_path, "vision").name == "vision_float16.npz"
    assert cache_path(config, tmp_path, "text").name == "text_float16.npz"
    config["pretrained"]["precision"] = "float32"
    assert cache_path(config, tmp_path, "vision").name == "vision_float32.npz"


def test_cache_source_rejects_canonicalized_text(tmp_path):
    dataset_dir, config = _tiny_dataset(tmp_path)
    text_src = cache_source(config, dataset_dir, "text")
    assert text_src["annotations_sha256"] == compute_file_sha256(
        dataset_dir / "language" / "config.yaml"
    )
    vision_src = cache_source(config, dataset_dir, "vision")
    assert vision_src["dataset_metadata_sha256"] == compute_file_sha256(
        dataset_dir / "metadata.json"
    )
    config["language"]["canonicalize_instructions"] = True
    with pytest.raises(ValueError, match="raw instructions"):
        cache_source(config, dataset_dir, "text")


def test_bind_embedding_caches_rejects_source_and_digest_mismatch(tmp_path):
    dataset_dir, config = _tiny_dataset(tmp_path)
    config["model"] = {"text_embedding_dim": 3}
    path = cache_path(config, tmp_path, "text")
    path.parent.mkdir(parents=True, exist_ok=True)
    source = cache_source(config, dataset_dir, "text")
    phrases = ["", "stay"]
    np.savez(
        path,
        source=json.dumps(source),
        phrases=phrases,
        features=np.zeros((2, 3), dtype=np.float32),
    )

    bind_embedding_caches(config, tmp_path)
    assert "text" in config["embedding_provenance"]
    assert config["embedding_provenance"]["text"]["embedding_sha256"] == compute_file_sha256(path)
    bind_embedding_caches(config, tmp_path)

    # Same source metadata, different feature bytes -> digest mismatch.
    np.savez(
        path,
        source=json.dumps(source),
        phrases=phrases,
        features=np.ones((2, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="differ from the checkpoint"):
        bind_embedding_caches(config, tmp_path)

    # Mismatched source metadata inside archive -> config mismatch.
    bad_source = {**source, "revision": "other-rev"}
    np.savez(
        path,
        source=json.dumps(bad_source),
        phrases=phrases,
        features=np.zeros((2, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="does not match the run configuration"):
        bind_embedding_caches(config, tmp_path)


@pytest.mark.parametrize(
    ("phrases", "features"),
    [
        (["", "stay"], np.zeros((2, 4), dtype=np.float32)),  # wrong width
        (["", "stay"], np.zeros((2, 3), dtype=np.float16)),  # wrong dtype
        (["", "stay"], np.array([[0.0, np.nan, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32)),
        (["", "stay"], np.array([[0.0, np.inf, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32)),
        (["stay", "left"], np.zeros((2, 3), dtype=np.float32)),  # missing empty string
        (["", ""], np.zeros((2, 3), dtype=np.float32)),  # duplicate phrase
    ],
)
def test_load_text_features_validates_shape_dtype_finiteness_and_empty_entry(
    tmp_path, phrases, features
):
    dataset_dir, config = _tiny_dataset(tmp_path)
    config["model"] = {"text_embedding_dim": 3}
    path = cache_path(config, tmp_path, "text")
    path.parent.mkdir(parents=True, exist_ok=True)
    source = cache_source(config, dataset_dir, "text")
    np.savez(path, source=json.dumps(source), phrases=phrases, features=features)
    with pytest.raises(ValueError, match="Invalid text embedding cache"):
        load_text_features(config, tmp_path)

    valid = np.arange(6, dtype=np.float32).reshape(2, 3)
    np.savez(path, source=json.dumps(source), phrases=["", "stay"], features=valid)
    loaded = load_text_features(config, tmp_path)
    assert set(loaded) == {"", "stay"}
    torch.testing.assert_close(loaded["stay"], torch.tensor([3.0, 4.0, 5.0]))


def test_cache_pretrained_text_and_vision_with_stub_encoder(tmp_path, monkeypatch, capsys):
    dataset_dir, config = _tiny_dataset(tmp_path)
    calls = {"text": 0, "vision": 0}

    class StubEncoder:
        def __init__(self, settings, device):
            self.settings = settings
            self.device = device

        def text(self, phrases):
            calls["text"] += 1
            return torch.arange(len(phrases) * 3, dtype=torch.float32).reshape(len(phrases), 3)

        def vision(self, frames):
            calls["vision"] += 1
            return torch.full((len(frames), 4), float(frames[0, 0, 0]), dtype=torch.float32)

    monkeypatch.setattr(cache_pretrained, "FrozenSiglip", StubEncoder)
    monkeypatch.setattr(cache_pretrained, "load_training_config", lambda _: config)
    monkeypatch.setattr(cache_pretrained, "resolve_data_root", lambda: tmp_path)

    for modality in ("text", "vision"):
        monkeypatch.setattr(
            sys,
            "argv",
            ["cache_pretrained.py", "--config", "unused.yaml", "--modality", modality],
        )
        cache_pretrained.main()
        first = json.loads(capsys.readouterr().out)
        assert first["reused"] is False
        assert first["embedding_sha256"] == compute_file_sha256(
            cache_path(config, tmp_path, modality)
        )

        # Second invocation reuses the existing cache without invoking the encoder again.
        cache_pretrained.main()
        second = json.loads(capsys.readouterr().out)
        assert second["reused"] is True
        assert second["embedding_sha256"] == first["embedding_sha256"]

    assert calls["text"] == 1
    assert calls["vision"] == 6  # 3 episodes, 3 frames each with batch_size=2 -> 2 batches/ep
    bind_embedding_caches(config, tmp_path)
    loaded_text = load_text_features(config, tmp_path)
    assert "" in loaded_text
    with np.load(cache_path(config, tmp_path, "vision"), allow_pickle=False) as archive:
        for ep_id in (0, 1, 2):
            arr = archive[str(ep_id)]
            assert arr.shape == (3, 4)
            assert arr.dtype == np.float32
            assert np.all(arr == float(ep_id + 1))

    # Incompatible existing cache raises.
    (dataset_dir / "metadata.json").write_text('{"episodes": []}', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["cache_pretrained.py", "--config", "unused.yaml", "--modality", "vision"],
    )
    with pytest.raises(ValueError, match="incompatible cache"):
        cache_pretrained.main()


def _provenance(
    *,
    modalities: tuple[str, ...] = ("vision",),
    model_id: str = "google/siglip-base-patch16-224",
    revision: str = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
    sha: str = "a" * 64,
) -> dict:
    return {
        modality: {
            "model_id": model_id,
            "revision": revision,
            "embedding_sha256": f"{modality}-{sha}",
        }
        for modality in modalities
    }


def _write_vision_runs(
    root: Path, ades: list[float], provenances: list[dict | None] | None = None
) -> None:
    for seed, ade in enumerate(ades):
        seed_dir = root / "pixels_speed" / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": "pixels_speed",
            "seed": seed,
            "test_ade_m": ade,
            "test_fde_m": ade * 2,
            "best_epoch": 5,
            "train_seconds": 10.0,
            "git": {"commit": "abc1234", "dirty": False},
        }
        prov = _provenance() if provenances is None else provenances[seed]
        if prov is not None:
            payload["embedding_provenance"] = prov
        (seed_dir / "final_metrics.json").write_text(json.dumps(payload), encoding="utf-8")


def test_report_pretrained_vision_ade_gate_and_provenance(tmp_path, monkeypatch):
    settings = {"training_seeds": [0, 1, 2], "vision_test_ade_max_m": 0.14}
    pass_dir = tmp_path / "pass"
    _write_vision_runs(pass_dir, [0.12, 0.13, 0.14])
    rows, summary = report_pretrained.vision_summary(pass_dir, settings)
    assert summary["competitive"] is True
    assert summary["embedding_provenance"] == _provenance()
    assert json.loads(rows[-1]["embedding_provenance"]) == _provenance()

    fail_dir = tmp_path / "fail"
    _write_vision_runs(fail_dir, [0.15, 0.16, 0.17])
    _, fail_summary = report_pretrained.vision_summary(fail_dir, settings)
    assert fail_summary["competitive"] is False

    missing_dir = tmp_path / "missing"
    _write_vision_runs(missing_dir, [0.12, 0.13, 0.14], [_provenance(), None, _provenance()])
    with pytest.raises(ValueError, match="Missing embedding_provenance"):
        report_pretrained.vision_summary(missing_dir, settings)

    mismatch_dir = tmp_path / "mismatch"
    _write_vision_runs(
        mismatch_dir,
        [0.12, 0.13, 0.14],
        [_provenance(), _provenance(revision="different-rev"), _provenance()],
    )
    with pytest.raises(ValueError, match="Inconsistent embedding_provenance"):
        report_pretrained.vision_summary(mismatch_dir, settings)

    # End-to-end CLI writes CSV and JSON with embedding_provenance.
    output = tmp_path / "out" / "vision.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "report_pretrained.py",
            "--vision-runs",
            str(pass_dir),
            "--output",
            str(output),
        ],
    )
    report_pretrained.main()
    written_json = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert written_json["embedding_provenance"] == _provenance()
    with output.open(encoding="utf-8", newline="") as stream:
        written_rows = list(csv.DictReader(stream))
    assert json.loads(written_rows[-1]["embedding_provenance"]) == _provenance()


def _write_language_runs(
    root: Path,
    followed_by_mode: dict[str, list[bool]],
    *,
    training_prov: list[dict] | None = None,
    open_prov: dict | None = None,
    closed_prov: dict | None = None,
) -> tuple[Path, Path]:
    default_prov = _provenance(modalities=("text",))
    open_run = root / "open"
    closed_run = root / "closed"
    open_run.mkdir(parents=True, exist_ok=True)
    closed_run.mkdir(parents=True, exist_ok=True)

    training_entries = []
    for seed in (0, 1, 2):
        entry = {
            "seed": seed,
            "train_seconds": 12.0,
            "best_epoch": 4,
            "git": {"commit": "abc1234", "dirty": False},
            "embedding_provenance": default_prov if training_prov is None else training_prov[seed],
        }
        training_entries.append(entry)
    (open_run / "training.json").write_text(json.dumps(training_entries), encoding="utf-8")

    open_cfg = {
        "training_seeds": [0, 1, 2],
        "embedding_provenance": default_prov if open_prov is None else open_prov,
    }
    (open_run / "config.yaml").write_text(yaml.safe_dump({"config": open_cfg}), encoding="utf-8")
    with (open_run / "open_loop.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["training_seed", "mode", "split", "label", "count", "ade_m", "fde_m"],
            lineterminator="\n",
        )
        writer.writeheader()
        for seed in (0, 1, 2):
            for mode in ABLATIONS:
                writer.writerow(
                    {
                        "training_seed": seed,
                        "mode": mode,
                        "split": "test",
                        "label": "maneuvers",
                        "count": 10,
                        "ade_m": 0.5 + 0.01 * seed,
                        "fde_m": 1.0 + 0.01 * seed,
                    }
                )
    (open_run / "wall_clock_seconds.txt").write_text("5.0\n", encoding="utf-8")

    n_maneuvers = len(followed_by_mode["correct"])
    seeds = list(range(100000, 100000 + n_maneuvers + 1))
    closed_cfg = {
        "evaluation": {"seed_start": 100000, "episodes": len(seeds)},
        "embedding_provenance": default_prov if closed_prov is None else closed_prov,
    }
    (closed_run / "config.yaml").write_text(
        yaml.safe_dump({"config": closed_cfg}), encoding="utf-8"
    )
    with (closed_run / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "training_seed",
            "seed",
            "mode",
            "instruction_text",
            "instruction_step",
            "instruction_reason",
            "requested_instruction",
            "instruction_accepted",
            "followed",
            "crashed",
            "fallback_count",
            "safety_checks",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for mode in ABLATIONS:
            outcomes = followed_by_mode.get(mode, [False] * n_maneuvers)
            for idx, env_seed in enumerate(seeds):
                is_maneuver = idx < n_maneuvers
                writer.writerow(
                    {
                        "training_seed": 0,
                        "seed": env_seed,
                        "mode": mode,
                        "instruction_text": "shift left" if is_maneuver else "stay",
                        "instruction_step": "5",
                        "instruction_reason": "",
                        "requested_instruction": "LANE_LEFT" if is_maneuver else "KEEP_LANE",
                        "instruction_accepted": "True",
                        "followed": str(outcomes[idx] if is_maneuver else True),
                        "crashed": "False",
                        "fallback_count": "1",
                        "safety_checks": "2",
                    }
                )
    (closed_run / "wall_clock_seconds.txt").write_text("7.5\n", encoding="utf-8")
    return open_run, closed_run


@pytest.mark.parametrize(
    ("case", "outcomes", "expected_pass"),
    [
        (
            "pass",
            {
                "correct": [True] * 6,
                "random": [False] * 6,
                "empty": [False] * 6,
                "no_language": [False] * 6,
            },
            True,
        ),
        (
            "fail_wrong_direction",
            {
                "correct": [False] * 6,
                "random": [True] * 6,
                "empty": [False] * 6,
                "no_language": [False] * 6,
            },
            False,
        ),
        (
            "fail_not_significant",
            {
                "correct": [True] * 4 + [False] * 2,
                "random": [False] * 6,
                "empty": [False] * 6,
                "no_language": [False] * 6,
            },
            False,
        ),
        (
            "tie",
            {
                "correct": [True] * 3 + [False] * 3,
                "random": [True] * 3 + [False] * 3,
                "empty": [True] * 3 + [False] * 3,
                "no_language": [False] * 6,
            },
            False,
        ),
    ],
)
def test_report_pretrained_text_mcnemar_gate_pass_fail_tie(tmp_path, case, outcomes, expected_pass):
    open_run, closed_run = _write_language_runs(tmp_path / case, outcomes)
    rows, summary = report_pretrained.language_summary(
        open_run, closed_run, {"text_mcnemar_alpha": 0.05}
    )
    assert summary["passes"] is expected_pass
    assert summary["embedding_provenance"] == _provenance(modalities=("text",))
    gate_row = next(row for row in rows if row["scope"] == "gate")
    assert json.loads(gate_row["embedding_provenance"]) == _provenance(modalities=("text",))


def test_report_pretrained_text_rejects_inconsistent_provenance(tmp_path):
    outcomes = {"correct": [True] * 6, "random": [False] * 6, "empty": [False] * 6}
    base = _provenance(modalities=("text",))
    other = _provenance(modalities=("text",), sha="b" * 64)
    open_run, closed_run = _write_language_runs(
        tmp_path / "closed_mismatch", outcomes, closed_prov=other
    )
    with pytest.raises(ValueError, match="Inconsistent embedding_provenance"):
        report_pretrained.language_summary(open_run, closed_run, {"text_mcnemar_alpha": 0.05})

    open_run, closed_run = _write_language_runs(
        tmp_path / "train_mismatch", outcomes, training_prov=[base, other, base]
    )
    with pytest.raises(ValueError, match="Inconsistent embedding_provenance"):
        report_pretrained.language_summary(open_run, closed_run, {"text_mcnemar_alpha": 0.05})


def test_train_script_records_embedding_provenance_in_final_metrics(tmp_path, monkeypatch):
    prov = _provenance(modalities=("vision",))
    config = load_config(CONFIGS / "model_siglip_vision.yaml")
    config = {
        "seed": 0,
        "data": {"version": "v-tiny"},
        "model": {"type": "pixels_speed", "vision_embedding_dim": 4},
        "dataset": {},
        "train": {"batch_size": 2, "num_threads": 1, "device": "cpu"},
    }
    dummy_model = torch.nn.Linear(2, 2)
    dummy_normalizer = type("DummyNorm", (), {"to_dict": lambda self: {"data_version": "v-tiny"}})()
    dummy_dataset = type("DummyDS", (), {"normalizer": dummy_normalizer})()
    dummy_loader = type("DummyLoader", (), {"dataset": dummy_dataset})()
    fake_ckpt = {
        "data_version": "v-tiny",
        "split_file_sha256": "split-sha",
        "git": {"commit": "abc1234", "dirty": False},
        "best_epoch": 2,
        "embedding_provenance": prov,
    }
    monkeypatch.setattr(train_script, "resolve_data_root", lambda: tmp_path)
    monkeypatch.setattr(train_script, "load_training_config", lambda *args: config)
    monkeypatch.setattr(
        train_script,
        "make_dataloaders",
        lambda *args, **kwargs: {"train": dummy_loader, "val": dummy_loader, "test": dummy_loader},
    )
    monkeypatch.setattr(train_script, "train", lambda *args, **kwargs: tmp_path / "best.pt")
    monkeypatch.setattr(train_script, "load_checkpoint", lambda *args: (dummy_model, fake_ckpt))
    monkeypatch.setattr(
        train_script, "score_splits", lambda *args: {"test_ade_m": 0.1, "test_fde_m": 0.2}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--config",
            str(CONFIGS / "model_siglip_vision.yaml"),
            "--seed",
            "0",
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
    )
    train_script.main()
    metrics = json.loads(
        (tmp_path / "runs" / "pixels_speed" / "seed0" / "final_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    assert metrics["embedding_provenance"] == prov
