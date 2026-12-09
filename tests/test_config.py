import subprocess
from pathlib import Path

import pytest

from hwil.config import load_config, resolve_data_root, save_run_config
from hwil.eval import load_eval_config

BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def test_load_base_config_with_nested_overrides():
    overrides = {"env": {"config": {"observation": {"features": ["presence", "x"]}}}}
    base = load_config(BASE_CONFIG)
    config = load_config(BASE_CONFIG, overrides)
    observation = config["env"]["config"]["observation"]

    assert config["env"]["id"] == base["env"]["id"]
    assert observation == {**base["env"]["config"]["observation"], "features": ["presence", "x"]}
    observation["features"].append("y")
    assert overrides["env"]["config"]["observation"]["features"] == ["presence", "x"]


def test_load_config_rejects_non_mapping(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("- first\n- second\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a YAML mapping"):
        load_config(path)


def test_four_second_response_window_fits_after_warmup():
    configs = BASE_CONFIG.parent
    original = load_config(configs / "eval_language.yaml")
    variant = load_config(configs / "eval_language_r4.yaml")
    assert variant == {
        **original,
        "closed_loop": {**original["closed_loop"], "response_steps": 20},
    }

    evaluation = load_eval_config(configs / variant["eval_config"])
    sequence = evaluation["sequence"]
    closed = variant["closed_loop"]
    warmup_s = (sequence["history_frames"] - 1) * sequence["dt"]
    response_s = closed["response_steps"] * sequence["dt"]
    assert response_s == pytest.approx(4.0)
    assert warmup_s + response_s <= closed["duration_s"]


def test_resolve_data_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HWIL_DATA_ROOT", raising=False)
    assert resolve_data_root() == tmp_path / "data"

    monkeypatch.setenv("HWIL_DATA_ROOT", "alternate-data")
    assert resolve_data_root() == tmp_path / "alternate-data"


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", "--template="], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=HWIL Tests",
            "-c",
            "user.email=hwil-tests@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "test: initial commit",
        ],
        cwd=repo,
        check=True,
    )
    return repo


@pytest.mark.parametrize("dirty", [False, True])
def test_save_run_config_records_git_provenance(git_repo, tmp_path, dirty):
    if dirty:
        (git_repo / "untracked.txt").touch()
    expected_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=git_repo, text=True
    ).strip()
    config = load_config(BASE_CONFIG, {"seed": 17})

    path = save_run_config(config, tmp_path / "runs" / "trial", repo_dir=git_repo)

    assert path.name == "config.yaml"
    assert load_config(path) == {
        "config": config,
        "git": {"commit": expected_commit, "dirty": dirty},
    }
