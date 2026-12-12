"""Run resumable DAgger collection, retraining, and paired closed-loop evaluation."""

import json
import multiprocessing as mp
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from highway_env.envs.common.abstract import AbstractEnv

from hwil.config import Config, git_provenance
from hwil.controller import to_env_action
from hwil.dagger import (
    DaggerRecorder,
    beta_schedule,
    iteration_seeds,
    make_dagger_dataloaders,
    mixed_action,
)
from hwil.data import Episode
from hwil.dataset import (
    Normalizer,
    compute_file_sha256,
    load_dataset_metadata,
    parse_episode_int_id,
)
from hwil.eval import evaluate_episode, held_out_seeds, load_eval_config
from hwil.train import load_checkpoint, load_training_config, train


@cache
def _policy(path: Path) -> tuple[torch.nn.Module, Normalizer]:
    model, checkpoint = load_checkpoint(path)
    return model, Normalizer.from_dict(checkpoint["normalization_stats"])


class DaggerRollout:
    """Attach recording and beta mixing to the shared closed-loop episode runner."""

    def __init__(self, recorder: DaggerRecorder, rng: Random) -> None:
        self.recorder = recorder
        self.rng = rng
        self.episode: Episode | None = None

    def start(self, env: AbstractEnv, seed: int) -> None:
        self.recorder.start_episode(seed, env)

    def action(self, env: AbstractEnv, action: np.ndarray) -> np.ndarray:
        label = self.recorder.record_frame()
        if label is None:
            raise RuntimeError("Cannot mix an action for a crashed ego")
        expert = to_env_action(*label.action, env.action_type)
        return mixed_action(expert, action, self.recorder.beta, self.rng)

    def finish(self, *, terminated: bool, truncated: bool) -> None:
        self.recorder.record_frame(terminated=terminated, truncated=truncated)
        self.episode = self.recorder.end_episode()


def _live_config(evaluation: Config, traffic: str) -> Config:
    env = evaluation["traffic_envs"][traffic]
    return {
        **evaluation,
        "env": {
            **env,
            "config": {
                **env["config"],
                "action": evaluation["learned_action"],
            },
        },
    }


def _collect_one(evaluation: Config, settings: Config, mixing_seed: int, seed: int) -> Episode:
    recorder = DaggerRecorder(**settings, seeds=[seed])
    rng = Random(mixing_seed * 100_000 + seed)
    hook = DaggerRollout(recorder, rng)
    evaluate_episode(evaluation, seed, _policy(Path(settings["policy_checkpoint"])), hook=hook)
    if hook.episode is None:
        raise RuntimeError("The rollout ended without recording its episode")
    return hook.episode


def _eval_one(
    evaluation: Config, checkpoints: dict[int, Path], job: tuple[str, int, int]
) -> Config:
    traffic, training_seed, seed = job
    return {
        "traffic": traffic,
        "policy": "transformer",
        "training_seed": training_seed,
        "seed": seed,
        **evaluate_episode(
            _live_config(evaluation, traffic), seed, _policy(checkpoints[training_seed])
        ),
    }


def _json_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=_json_scalar) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def _read_json(path: Path) -> Config:
    return json.loads(path.read_text(encoding="utf-8"))


def _single_thread() -> None:
    torch.set_num_threads(1)


def _evaluation_key(row: Config) -> tuple[str, int, int]:
    return row["traffic"], row["training_seed"], row["seed"]


def _evaluate(
    pool: ProcessPoolExecutor,
    evaluation: Config,
    checkpoints: dict[int, Path],
    seeds: Iterable[int],
    path: Path,
) -> list[Config]:
    # Persist results as they complete so an interrupted evaluation can continue.
    rows = []
    seen = set()
    if path.is_file():
        with path.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                row = json.loads(line)
                key = _evaluation_key(row)
                if key in seen:
                    raise ValueError(f"Duplicated evaluation episode {key}")
                rows.append(row)
                seen.add(key)
    jobs = [
        (traffic, training_seed, seed)
        for seed in seeds
        for traffic in evaluation["traffic_envs"]
        for training_seed in checkpoints
    ]
    if not seen <= set(jobs):
        raise ValueError("Existing evaluation episodes do not match the paired jobs")
    remaining = [job for job in jobs if job not in seen]
    with path.open("a", encoding="utf-8") as stream:
        for row in pool.map(partial(_eval_one, evaluation, checkpoints), remaining):
            stream.write(json.dumps(row, default=_json_scalar, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            if len(rows) % 20 == 0 or len(rows) == len(jobs):
                print(f"  held-out evaluation {len(rows)}/{len(jobs)}", flush=True)
    return rows


def _train_seed(
    config: Config, data_root: Path, repo_dir: Path, iteration: int, seed: int, run_dir: Path
) -> tuple[Path, Config, int, int]:
    version = f"v1-dagger{iteration}"
    effective = {
        **config,
        "seed": seed,
        "data": {
            **config["data"],
            "version": version,
            "versions": ["v1", *(f"v1-dagger{i}" for i in range(1, iteration + 1))],
        },
        "dataset": {**config["dataset"], "loader_seed": seed},
    }
    loaders = make_dagger_dataloaders(effective, iteration, data_root=data_root)
    dataset = loaders["train"].dataset
    normalizer = dataset.normalizer
    latest_ids = {
        parse_episode_int_id(entry["episode_id"])
        for entry in load_dataset_metadata(data_root / "datasets" / version)["episodes"]
    }
    windows_added = int(np.isin(dataset.raw_windows.episode_id, list(latest_ids)).sum())

    path = run_dir / "best.pt"
    metrics_path = run_dir / "training.json"
    if metrics_path.is_file():
        summary = _read_json(metrics_path)
        if summary["checkpoint_sha256"] != compute_file_sha256(path):
            raise ValueError(f"Checkpoint hash changed at {path}")
    else:
        print(f"  retraining Transformer seed {seed} from scratch", flush=True)
        torch.set_num_threads(effective["train"]["num_threads"])
        started = perf_counter()
        path = train(
            effective,
            loaders["train"],
            loaders["val"],
            normalizer,
            normalization_stats=normalizer.to_dict(),
            run_dir=run_dir,
            repo_dir=repo_dir,
        )
        _, checkpoint = load_checkpoint(path)
        summary = {
            "seed": seed,
            "seconds": perf_counter() - started,
            "best_epoch": checkpoint["best_epoch"],
            "val_ade_m": checkpoint["val_metrics"]["val_ade_m"],
            "checkpoint_sha256": compute_file_sha256(path),
        }
        _write_json(metrics_path, summary)
    return path, summary, windows_added, len(dataset)


def _load_or_init_provenance(
    root: Path,
    repo_dir: Path,
    config: Config,
    evaluation: Config,
    baseline: Path,
    initial: Path,
) -> Config:
    git = git_provenance(repo_dir)
    if git["dirty"]:
        raise RuntimeError("DAgger runs require a clean committed tree")
    provenance = {
        "git": git,
        "config": config,
        "evaluation": evaluation,
        "baseline_episodes_sha256": compute_file_sha256(baseline),
        "initial_checkpoint_sha256": compute_file_sha256(initial),
    }
    snapshot = root / "run.json"
    if snapshot.is_file():
        if _read_json(snapshot) != provenance:
            raise ValueError("Existing DAgger run provenance differs from these settings")
    else:
        _write_json(snapshot, provenance)
    return provenance


def _collect_iteration(
    pool: ProcessPoolExecutor,
    config: Config,
    evaluation: Config,
    *,
    data_root: Path,
    repo_dir: Path,
    iteration: int,
    beta: float,
    previous: Path,
    seeds: range,
    collected_path: Path,
) -> None:
    if collected_path.is_file():
        return
    settings = config["dagger"]
    collection_started = perf_counter()
    recorder_settings = {
        "data_root": data_root,
        "iteration": iteration,
        "beta": beta,
        "policy_checkpoint": previous,
        "neighbors": config["data"]["neighbors"],
        "prediction_steps": config["sequence"]["prediction_steps"],
        "dt": config["sequence"]["dt"],
        "relabel_every": settings["relabel_every"],
        "repo_dir": repo_dir,
    }
    recorder = DaggerRecorder(**recorder_settings, seeds=seeds)
    collect = partial(
        _collect_one,
        _live_config(evaluation, "normal"),
        recorder_settings,
        settings["mixing_seed"],
    )
    for count, (seed, episode) in enumerate(
        zip(seeds, pool.map(collect, seeds), strict=True), start=1
    ):
        recorder.add_episode(seed, episode)
        if count % 6 == 0 or count == len(seeds):
            print(f"  collected {count}/{len(seeds)} episodes", flush=True)
    recorder.save()
    _write_json(collected_path, {"seconds": perf_counter() - collection_started})


def run_dagger(
    config_path: Path,
    data_root: Path,
    repo_dir: Path,
    through_iteration: int | None,
) -> tuple[Path, Config, list[Config]]:
    """Execute completed stages once and reuse their outputs on a clean-tree resume."""
    config = load_training_config(config_path)
    settings = config["dagger"]
    iterations = settings["iterations"]
    if config["model"]["type"] != "transformer" or not 3 <= iterations <= 5:
        raise ValueError("DAgger requires a Transformer and 3–5 iterations")
    through = iterations if through_iteration is None else through_iteration
    if not 1 <= through <= iterations:
        raise ValueError("--through-iteration must be within the configured rounds")

    evaluation = load_eval_config(config_path.parent / settings["evaluation_config"])
    root = data_root / "runs" / "dagger_v1"
    initial = data_root / "runs" / "transformer" / "seed0" / "best.pt"
    provenance = _load_or_init_provenance(
        root, repo_dir, config, evaluation, data_root / settings["baseline_episodes"], initial
    )

    base_meta = load_dataset_metadata(data_root / "datasets" / "v1")
    used_seeds = [entry["seed"] for entry in base_meta["episodes"]]
    for iteration in range(1, iterations + 1):
        used_seeds.extend(
            iteration_seeds(iteration, settings["seed_start"], settings["episodes_per_iteration"])
        )
    if len(set(used_seeds)) != len(used_seeds):
        raise ValueError("DAgger seed range overlaps the original collection")
    eval_settings = evaluation["evaluation"]
    eval_seeds = held_out_seeds(eval_settings["seed_start"], eval_settings["episodes"], used_seeds)

    if "forkserver" in mp.get_all_start_methods():
        mp.set_forkserver_preload(["hwil.dagger_run"])
        context = mp.get_context("forkserver")
    else:
        context = mp.get_context("spawn")
    summaries = []
    previous = initial
    with ProcessPoolExecutor(
        max_workers=settings["workers"], mp_context=context, initializer=_single_thread
    ) as pool:
        for iteration in range(1, through + 1):
            started = perf_counter()
            round_dir = root / f"iteration{iteration}"
            summary_path = round_dir / "summary.json"
            if summary_path.is_file():
                summaries.append(_read_json(summary_path))
                previous = round_dir / "seed0" / "best.pt"
                continue

            beta = beta_schedule(iteration, settings["beta0"], settings["decay"])
            seeds = iteration_seeds(
                iteration, settings["seed_start"], settings["episodes_per_iteration"]
            )
            version = f"v1-dagger{iteration}"
            collected = round_dir / "collection.json"
            print(f"Iteration {iteration}/{iterations} ({version}, beta={beta:g})", flush=True)
            _collect_iteration(
                pool,
                config,
                evaluation,
                data_root=data_root,
                repo_dir=repo_dir,
                iteration=iteration,
                beta=beta,
                previous=previous,
                seeds=seeds,
                collected_path=collected,
            )

            train_seeds = (
                eval_settings["training_seeds"]
                if iteration == iterations
                else settings["intermediate_training_seeds"]
            )
            checkpoints = {}
            runs = []
            for seed in train_seeds:
                path, metrics, added, cumulative = _train_seed(
                    config, data_root, repo_dir, iteration, seed, round_dir / f"seed{seed}"
                )
                checkpoints[seed] = path
                runs.append(metrics)
            eval_started = perf_counter()
            episodes = _evaluate(
                pool, evaluation, checkpoints, eval_seeds, round_dir / "episodes.jsonl"
            )
            counts = load_dataset_metadata(data_root / "datasets" / version)["counts"]
            collection_seconds = _read_json(collected)["seconds"]
            evaluation_seconds = perf_counter() - eval_started
            summary = {
                "iteration": iteration,
                "beta": beta,
                "counts": counts,
                "windows_added": added,
                "train_windows": cumulative,
                "training": runs,
                "collection_seconds": collection_seconds,
                "evaluation_seconds": evaluation_seconds,
                "seconds": perf_counter() - started,
                "episodes": episodes,
            }
            _write_json(summary_path, summary)
            summaries.append(summary)
            previous = checkpoints[0]
            print(
                f"Completed iteration {iteration} in {summary['seconds']:.1f}s"
                f" (collection {collection_seconds:.1f}s, evaluation {evaluation_seconds:.1f}s)",
                flush=True,
            )
    return root, provenance, summaries
