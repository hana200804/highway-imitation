"""Display a release prediction, one simulated episode, and optional language validation."""

import argparse
from collections.abc import Iterator
from importlib.util import find_spec
from pathlib import Path
from pprint import pprint

import matplotlib.pyplot as plt
import numpy as np
import torch

from hwil.config import Config, load_config, resolve_data_root
from hwil.controller import load_controller_config
from hwil.data import EVAL_SEED_START, collect_episode, load_data_config
from hwil.dataset import (
    build_window,
    compute_file_sha256,
    load_episode_npz,
    parse_episode_int_id,
)
from hwil.eval import evaluate_episode
from hwil.export import Prediction, Predictor
from hwil.split import load_split

_REPO = Path(__file__).resolve().parents[1]
_RAW_FIELDS = ("t", "ego", "neighbors", "neighbor_mask")
type Episode = dict[str, np.ndarray]
type Replay = tuple[str, Episode, int, Episode, Prediction]


def held_out_episodes(
    predictor: Predictor, data_root: Path, config: Config, *, quick: bool
) -> Iterator[tuple[str, Episode]]:
    if not quick:
        # This seed is outside the release's v1 and DAgger training ranges.
        seed = EVAL_SEED_START - 1
        yield f"expert seed {seed}", collect_episode(config, seed=seed).arrays
        return
    dataset = data_root / "datasets" / predictor.manifest["data_version"]
    split = dataset / "splits" / "split.json"
    if compute_file_sha256(split) != predictor.manifest["split_file_sha256"]:
        raise ValueError("The held-out split differs from the release manifest")
    for episode_id in load_split(split)["test"]:
        stem = f"episode_{parse_episode_int_id(episode_id):06d}"
        yield stem, load_episode_npz(dataset / f"{stem}.npz")


def select_window(predictor: Predictor, episodes: Iterator[tuple[str, Episode]]) -> Replay:
    first = None
    k, n = predictor.history_frames, predictor.prediction_steps
    for name, episode in episodes:
        for t in range(k - 1, len(episode["t"]) - n):
            history = {key: episode[key][t - k + 1 : t + 1] for key in _RAW_FIELDS}
            prediction = predictor.predict(
                history, now=float(history["t"][-1]), return_command=True
            )
            replay = name, episode, t, history, prediction
            if prediction.accepted:
                return replay
            if first is None:
                first = replay
    if first is None:
        raise ValueError("No held-out episode contains a full history and future trajectory")
    return first


def show_replay(predictor: Predictor, replay: Replay, plot_path: Path) -> None:
    name, episode, t, history, prediction = replay
    k, n, dt = predictor.history_frames, predictor.prediction_steps, predictor.dt
    expert = build_window(episode, t, history_frames=k, prediction_steps=n)["target"]
    print(f"{name}, frame {t} (zero-based), {k} history frames, {n} waypoints, dt={dt:g} s")
    shapes = {key: value.shape for key, value in history.items()}
    print(f"World-frame history shapes: {shapes}")
    print("Units: position in m, heading in rad, speed in m/s, simulator timestamps in s")
    print(f"Waypoint contract: float32 ({n}, 2) in ego-frame m, +x forward and +y right")
    print(f"History timestamps: {history['t'].tolist()}")
    print(f"Observation timestamp: {prediction.timestamp} s")
    print(f"Observation age: {prediction.observation_age_s} s, latency: {prediction.latency_ms} ms")
    print(f"Safety accepted={prediction.accepted}, reason={prediction.reason}")
    print(f"Command (m/s², rad): {prediction.command}; normalized action: {prediction.env_action}")

    stale_time = float(history["t"][-1]) + predictor.max_age_s + dt
    stale = predictor.predict(history, now=stale_time)
    print(
        f"Stale replay accepted={stale.accepted}, reason={stale.reason}, "
        f"fallback={stale.fallback_command}"
    )

    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    ax.plot(expert[:, 0], expert[:, 1], "o-", label="Expert")
    if prediction.waypoints is not None:
        xy = prediction.waypoints
        ax.plot(xy[:, 0], xy[:, 1], "x--", label="Predictor")
    else:
        print("All held-out windows were rejected. Only the expert trajectory is available.")
    ax.scatter(0, 0, marker="+", color="black", label="Ego at t")
    ax.set(xlabel="Forward x (m)", ylabel="Rightward y (m)", title="Waypoints in the ego frame")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)


def show_instructions(release_dir: Path | None) -> None:
    if release_dir is None or find_spec("hwil.language") is None:
        print("Instruction validation skipped. It requires a language release and Phase 7.")
        return
    from hwil.language import EgoState, InstructionValidator, Scene, ValidatorConfig, WordTokenizer

    config = load_config(_REPO / "configs" / "language.yaml")
    tokenizer = WordTokenizer.load(release_dir / "tokenizer.json")
    validator = InstructionValidator(tokenizer, ValidatorConfig(**config["validator"]))
    ego = EgoState(lane_index=1, speed_mps=25.0)
    scene = Scene(lane_count=4, speed_limit_mps=30.0)
    commands = config["paraphrases"]["train"]["KEEP_LANE"]
    keep_lane = next(
        (
            text
            for text in commands
            if all(tokenizer.is_known(word) for word in text.lower().split())
        ),
        commands[0],
    )
    for text in (keep_lane, "Teleport now"):
        decision = validator.check(text, ego, scene)
        print(f"{text!r}: accepted={decision.accepted}, reason={decision.reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--language-release", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data_root = resolve_data_root()
    predictor = Predictor(args.release)
    config = load_data_config(_REPO / "notebooks" / "demo_data.yaml")
    config["data"]["neighbors"] = predictor.max_neighbors
    config["sequence"] = predictor.config["sequence"]
    show_replay(
        predictor,
        select_window(predictor, held_out_episodes(predictor, data_root, config, quick=args.quick)),
        data_root / "waypoints.png",
    )

    packaged_control = args.release / "controller.yaml"
    control = load_controller_config(
        packaged_control if packaged_control.is_file() else _REPO / "configs" / "controller.yaml"
    )
    config.update(controller=control["controller"], safety=control["safety"])
    config["env"]["config"]["action"] = control["env"]["config"]["action"]
    metrics = evaluate_episode(config, EVAL_SEED_START, (predictor.model, predictor.normalizer))
    print(f"Closed-loop seed: {EVAL_SEED_START}")
    pprint(
        {
            key: metrics[key]
            for key in (
                "crashed",
                "distance_m",
                "mean_speed_mps",
                "mean_abs_jerk_mps3",
                "off_road_steps",
                "safety_checks",
                "fallback_count",
            )
        }
    )
    rejections = {
        key.removeprefix("reject_"): count
        for key, count in metrics.items()
        if key.startswith("reject_")
    }
    print("Safety rejections by reason")
    pprint(rejections)
    show_instructions(args.language_release)


if __name__ == "__main__":
    main()
