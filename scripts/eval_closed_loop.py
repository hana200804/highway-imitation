"""Evaluate IDM/MOBIL and learned waypoint policies in closed loop on held-out seeds."""

import argparse
import csv
import multiprocessing as mp
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from time import perf_counter

import torch

from hwil.config import Config, load_config, resolve_data_root, save_run_config
from hwil.controller import load_controller_config
from hwil.data import load_data_config
from hwil.dataset import Normalizer, compute_file_sha256, load_dataset_metadata
from hwil.eval import evaluate_episode, held_out_seeds
from hwil.eval_report import POLICIES, write_report
from hwil.train import load_checkpoint

REPO_DIR = Path(__file__).resolve().parents[1]
type Job = tuple[str, str, int | None, int]


def load_eval_config(path: Path) -> Config:
    """Use collection settings for traffic and controller settings for learned actions."""
    config = load_config(path)
    data = load_data_config(path.parent / config["data_config"])
    control = load_controller_config(path.parent / config["controller_config"])
    traffic = config["evaluation"]["traffic"]
    if traffic.keys() != {"normal", "dense"} or traffic["normal"]:
        raise ValueError("Use the unchanged collection settings for normal traffic")
    if set(traffic["dense"]) - {"vehicles_density", "vehicles_count"}:
        raise ValueError("Dense traffic may only vary vehicle density or count")
    if (
        not traffic["dense"]
        or any(value < data["env"]["config"][key] for key, value in traffic["dense"].items())
        or not any(value > data["env"]["config"][key] for key, value in traffic["dense"].items())
    ):
        raise ValueError("Dense traffic must increase vehicle density or count")
    training_seeds = config["evaluation"]["training_seeds"]
    if not training_seeds or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("training_seeds must contain distinct checkpoint seeds")
    if config["evaluation"]["workers"] < 1:
        raise ValueError("At least one worker is required")
    return {
        **config,
        "data": data["data"],
        "sequence": data["sequence"],
        "controller": control["controller"],
        "safety": control["safety"],
        "learned_action": control["env"]["config"]["action"],
        "traffic_envs": {
            name: {"id": data["env"]["id"], "config": {**data["env"]["config"], **overrides}}
            for name, overrides in traffic.items()
        },
    }


def _checkpoint_path(data_root: Path, policy: str, seed: int) -> Path:
    return data_root / "runs" / policy / f"seed{seed}" / "best.pt"


def _validate_checkpoints(config: Config, data_root: Path, dataset_dir: Path) -> Config:
    split_hash = compute_file_sha256(dataset_dir / "splits" / "split.json")
    expected_norm = Normalizer.load(dataset_dir / "splits" / "normalizer.json").to_dict()
    hashes = {}
    for policy in POLICIES[1:]:
        for seed in config["evaluation"]["training_seeds"]:
            path = _checkpoint_path(data_root, policy, seed)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            run = checkpoint["run_config"]
            if (
                checkpoint["data_version"] != config["data"]["version"]
                or checkpoint["split_file_sha256"] != split_hash
                or checkpoint["normalization_stats"] != expected_norm
                or checkpoint["model_config"]["model"]["type"] != policy
                or checkpoint["model_config"]["sequence"] != config["sequence"]
                or run["data"]["neighbors"] != config["data"]["neighbors"]
                or run["seed"] != seed
            ):
                raise ValueError(f"Checkpoint does not match evaluation data or settings: {path}")
            hashes[str(path.relative_to(data_root))] = compute_file_sha256(path)
    return {"split_sha256": split_hash, "checkpoint_sha256": hashes}


@cache
def _load_policy(path: Path) -> tuple[torch.nn.Module, Normalizer]:
    model, checkpoint = load_checkpoint(path)
    return model, Normalizer.from_dict(checkpoint["normalization_stats"])


def _run_job(config: Config, data_root: Path, job: Job) -> Config:
    traffic, policy, training_seed, seed = job
    env = config["traffic_envs"][traffic]
    learned = None
    if training_seed is not None:
        env = {**env, "config": {**env["config"], "action": config["learned_action"]}}
        learned = _load_policy(_checkpoint_path(data_root, policy, training_seed))
    metrics = evaluate_episode({**config, "env": env}, seed, learned)
    return {
        "traffic": traffic,
        "policy": policy,
        "training_seed": training_seed,
        "seed": seed,
        **metrics,
    }


def _single_torch_thread() -> None:
    torch.set_num_threads(1)


def _run_jobs(config: Config, data_root: Path, jobs: list[Job]) -> Iterator[Config]:
    run = partial(_run_job, config, data_root)
    workers = config["evaluation"]["workers"]
    if workers == 1:
        previous_threads = torch.get_num_threads()
        _single_torch_thread()
        try:
            yield from map(run, jobs)
        finally:
            _load_policy.cache_clear()
            torch.set_num_threads(previous_threads)
        return
    if "forkserver" in mp.get_all_start_methods():
        # Share read-only imports without forking a process that has started PyTorch work.
        mp.set_forkserver_preload(["hwil.eval"])
        context = mp.get_context("forkserver")
    else:
        context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, initializer=_single_torch_thread
    ) as pool:
        yield from pool.map(run, jobs)


def run_evaluation(config: Config, data_root: Path, results_dir: Path) -> Path:
    """Write an auditable run directory and aggregate results."""
    started = perf_counter()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = data_root / "eval" / f"closed_loop_v1_{timestamp}"
    dataset_dir = data_root / "datasets" / config["data"]["version"]
    metadata = load_dataset_metadata(dataset_dir)
    start, count = (config["evaluation"][key] for key in ("seed_start", "episodes"))
    seeds = held_out_seeds(start, count, (entry["seed"] for entry in metadata["episodes"]))
    provenance = _validate_checkpoints(config, data_root, dataset_dir)
    snapshot = save_run_config({**config, **provenance}, run_dir, repo_dir=REPO_DIR)
    git = load_config(snapshot)["git"]
    jobs = [
        (traffic, policy, training_seed, seed)
        for seed in seeds
        for traffic in config["traffic_envs"]
        for policy in POLICIES
        for training_seed in (
            [None] if policy == "expert" else config["evaluation"]["training_seeds"]
        )
    ]
    print(f"Running {len(jobs)} episodes from {git['commit'][:7]} into {run_dir}", flush=True)
    rows = []
    with (run_dir / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        for row in _run_jobs(config, data_root, jobs):
            if not rows:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows) % 100 == 0:
                stream.flush()
                print(
                    f"{len(rows)}/{len(jobs)} episodes in {perf_counter() - started:.1f}s",
                    flush=True,
                )
    elapsed = perf_counter() - started
    (run_dir / "wall_clock_seconds.txt").write_text(f"{elapsed:.6f}\n", encoding="utf-8")
    write_report(rows, results_dir, config, git["commit"], elapsed)
    print(f"Completed {len(rows)} episodes in {elapsed:.2f}s", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to evaluation YAML")
    parser.add_argument("--results-dir", type=Path, default=REPO_DIR / "results")
    args = parser.parse_args()
    run_evaluation(load_eval_config(args.config), resolve_data_root(), args.results_dir)


if __name__ == "__main__":
    main()
