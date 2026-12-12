"""Run the v1 instruction ablations and write raw measurements and provenance."""

import argparse
import csv
import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.kinematics import Vehicle

from hwil.config import Config, load_inherited_config, resolve_data_root, save_run_config
from hwil.dataset import Normalizer, compute_file_sha256, load_dataset_metadata
from hwil.eval import evaluate_episode, held_out_seeds, load_eval_config
from hwil.language import (
    ABLATIONS,
    Instruction,
    InstructionValidator,
    Reason,
    ValidatorConfig,
    WordTokenizer,
)
from hwil.language_eval import (
    BenchmarkInstructionValidator,
    InstructionRollout,
)
from hwil.language_eval import (
    select_feasible_request as choose_request,
)
from hwil.language_open_loop import score_language_split
from hwil.open_loop import held_out_loaders
from hwil.pixels import PIXEL_POLICY_TYPES
from hwil.pretrained import FrozenSiglip, bind_embedding_caches, load_text_features
from hwil.train import load_checkpoint

REPO = Path(__file__).resolve().parents[1]
PROBES = {
    Reason.NO_SUCH_LANE: "Shift left",
    Reason.TARGET_LANE_OCCUPIED: "Shift left",
    Reason.AT_SPEED_LIMIT: "Speed up",
    Reason.OUT_OF_VOCAB: "xyzzy blorf",
    Reason.EMPTY: "",
}


def checkpoint_paths(root: Path, runs: Path, config: Config, seeds: Sequence[int]) -> dict:
    """Resolve paired language and baseline checkpoint paths for each training seed."""
    version = config["data"]["version"]
    model = config.get("model_type", "transformer")
    baseline = root / "runs" / config.get("baseline_runs_subdir", "") / model
    return {
        seed: {
            "language": runs / f"{model}_language_{version}" / f"seed{seed}" / "best.pt",
            "baseline": baseline / f"seed{seed}" / "best.pt",
        }
        for seed in seeds
    }


def load_pair(
    paths: dict, seed: int, config: Config, normalizer: Normalizer
) -> tuple[dict, Config]:
    """Load and verify matched language and no-language checkpoints for one seed."""
    models, checkpoints = {}, {}
    model_type = config.get("model_type", "transformer")
    for key, path in paths.items():
        model, checkpoint = load_checkpoint(path)
        model_config = checkpoint["model_config"]
        run = checkpoint["run_config"]
        if (
            bool(model_config["model"].get("language")) != (key == "language")
            or model_config["model"]["type"] != model_type
            or model_config["sequence"] != config["sequence"]
            or checkpoint["normalization_stats"] != normalizer.to_dict()
            or checkpoint["data_version"] != normalizer.data_version
            or checkpoint["split_file_sha256"] != normalizer.split_file_sha256
            or run["data"]["neighbors"] != config["data"]["neighbors"]
            or run["seed"] != seed
        ):
            raise ValueError(f"Checkpoint does not match evaluation settings: {path}")
        if model_type in PIXEL_POLICY_TYPES:
            observation = config["traffic_envs"]["normal"]["config"]["observation"]
            expected = {**observation, "observation_shape": list(observation["observation_shape"])}
            if run["env"]["config"]["observation"] != expected:
                raise ValueError(f"Checkpoint observation does not match pixel settings: {path}")
        models[key], checkpoints[key] = model, checkpoint
    return models, checkpoints["language"]


def open_loop_rows(
    paths: dict, config: Config, root: Path, normalizer: Normalizer
) -> Iterator[Config]:
    """Yield per-class open-loop ADE/FDE rows across seeds, splits, and ablation modes."""
    for seed, pair in paths.items():
        models, checkpoint = load_pair(pair, seed, config, normalizer)
        tokenizer = WordTokenizer.from_dict(checkpoint["tokenizer"])
        run = checkpoint["run_config"]
        loaders, _ = held_out_loaders(run, root, normalizer, tokenizer=tokenizer)
        baseline_loaders = loaders
        if run.get("model", {}).get("vision_embedding_dim"):
            baseline_model = {
                key: value for key, value in run["model"].items() if key != "vision_embedding_dim"
            }
            baseline_run = {
                **run,
                "model": baseline_model,
                "embedding_provenance": {"text": run["embedding_provenance"]["text"]},
            }
            baseline_loaders, _ = held_out_loaders(
                baseline_run, root, normalizer, tokenizer=tokenizer
            )
        for mode in ABLATIONS:
            device = config.get("open_loop_device", "cpu")
            model = models["baseline" if mode == "no_language" else "language"].to(device)
            mode_loaders = baseline_loaders if mode == "no_language" else loaders
            for split, loader in mode_loaders.items():
                scores = score_language_split(
                    model,
                    loader,
                    normalizer,
                    split=split,
                    mode=mode,
                    seed=config["ablation_seed"],
                    device=device,
                )
                for label, score in scores.items():
                    yield {
                        "training_seed": seed,
                        "mode": mode,
                        "split": split,
                        "label": label,
                        **score,
                    }
        print(f"Open loop complete for training seed {seed}", flush=True)


def prepare_probe(env: AbstractEnv, reason: Reason, gap: float) -> None:
    """Configure a deterministic simulator state that triggers ``reason`` rejection."""
    ego = env.vehicle
    if reason == Reason.AT_SPEED_LIMIT:
        ego.speed = ego.lane.speed_limit
    if reason == Reason.TARGET_LANE_OCCUPIED:
        start, end, lane = ego.lane_index
        distance, _ = ego.lane.local_coordinates(ego.position)
        env.road.vehicles.append(
            Vehicle.make_on_lane(env.road, (start, end, lane - 1), distance + gap, speed=ego.speed)
        )


def closed_loop_rows(
    paths: dict,
    config: Config,
    normalizer: Normalizer,
    seeds: range,
    *,
    probes: bool = False,
    modes: Sequence[str] = ABLATIONS,
    data_root: Path | None = None,
) -> Iterator[Config]:
    """Yield closed-loop rollout metrics across held-out seeds or invalid-command probes."""
    closed = config["closed_loop"]
    checkpoint_seed = closed["checkpoint_seed"]
    models, checkpoint = load_pair(paths[checkpoint_seed], checkpoint_seed, config, normalizer)
    tokenizer = WordTokenizer.from_dict(checkpoint["tokenizer"])
    annotation = checkpoint["run_config"]["language"]["annotations"]
    phrases = annotation["paraphrases"]["held_out"]
    validator_config = ValidatorConfig(**annotation["validator"])
    run = checkpoint["run_config"]
    root = data_root if data_root is not None else resolve_data_root()
    bind_embedding_caches(run, root)
    features = load_text_features(run, root)
    encoder = (
        FrozenSiglip(run["pretrained"], config["pretrained_device"])
        if run.get("model", {}).get("vision_embedding_dim")
        else None
    )
    if probes and features is not None:
        raise ValueError("Unlabelled parser probes do not apply to the frozen-text benchmark")
    normal = config["traffic_envs"]["normal"]
    env_settings = {
        **normal["config"],
        "action": config["learned_action"],
        "duration": closed["duration_s"],
    }
    cases = (
        ((seeds.start, "correct", reason) for reason in PROBES)
        if probes
        else ((seed, mode, None) for seed in seeds for mode in modes)
    )
    for index, (seed, mode, reason) in enumerate(cases, start=1):
        validator = (
            BenchmarkInstructionValidator(tokenizer, validator_config, phrases)
            if features is not None
            else InstructionValidator(tokenizer, validator_config)
        )
        draw_seed = config["ablation_seed"] + seed
        setup = None
        settings = env_settings
        if reason is None:
            source = partial(
                choose_request,
                preferred=(seed - seeds.start) % len(Instruction),
                pools=phrases,
                validator=validator,
                seed=draw_seed,
            )
        else:
            settings = {
                **env_settings,
                "duration": closed["probe_duration_s"],
                "vehicles_count": 0,
                "initial_lane_id": 0 if reason == Reason.NO_SUCH_LANE else 1,
            }

            def source(env: AbstractEnv, text: str = PROBES[reason]) -> str:
                del env
                return text

            setup = partial(prepare_probe, reason=reason, gap=closed["probe_gap_m"])
        rollout = InstructionRollout(
            source,
            validator,
            phrases,
            mode=mode,
            seed=draw_seed,
            response_steps=closed["response_steps"],
            speed_delta_mps=closed["speed_delta_mps"],
            text_features=features,
        )
        model = models["baseline" if mode == "no_language" else "language"]
        extra = (
            {"vision_encoder": encoder.vision}
            if encoder is not None and mode != "no_language"
            else {}
        )
        row = evaluate_episode(
            {**config, "env": {"id": normal["id"], "config": settings}},
            seed,
            (model, normalizer),
            instruction_source=rollout,
            prepare_env=setup,
            **extra,
        )
        if reason is not None and (
            row["instruction_reason"] != reason or row["input_instruction"] != Instruction.KEEP_LANE
        ):
            raise ValueError(f"Invalid probe {reason} did not reject and fall back: {row}")
        yield {
            "training_seed": checkpoint_seed,
            "seed": seed,
            "mode": mode,
            "expected_reason": reason,
            **row,
        }
        if index % 40 == 0:
            print(f"Closed loop complete for {index} episodes", flush=True)


def write_rows(path: Path, rows: Iterable[Config]) -> int:
    """Stream dictionary rows into a new CSV file and return the row count."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        count = 0
        for row in rows:
            if not count:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            count += 1
            if count % 40 == 0:
                stream.flush()
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--section", choices=("open", "closed", "all"), default="all")
    args = parser.parse_args()
    root = resolve_data_root()
    config = load_inherited_config(args.config)
    config.update(load_eval_config(args.config.parent / config["eval_config"]))
    torch.set_num_threads(config["num_threads"])
    version = config["data"]["version"]
    dataset = root / "datasets" / version
    normalizer = Normalizer.load(dataset / "splits" / "normalizer.json")
    split_hash = compute_file_sha256(dataset / "splits" / "split.json")
    if (normalizer.data_version, normalizer.split_file_sha256) != (version, split_hash):
        raise ValueError("Normalizer provenance does not match the configured data")
    evaluation = config["evaluation"]
    metadata = load_dataset_metadata(dataset)
    env_seeds = held_out_seeds(
        evaluation["seed_start"],
        evaluation["episodes"],
        (row["seed"] for row in metadata["episodes"]),
    )
    seeds = (
        config["training_seeds"]
        if args.section != "closed"
        else [config["closed_loop"]["checkpoint_seed"]]
    )
    paths = checkpoint_paths(root, args.runs_dir, config, seeds)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / "eval" / f"language_{version}_{args.section}_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    provenance = {
        seed: {role: compute_file_sha256(path) for role, path in pair.items()}
        for seed, pair in paths.items()
    }
    embedding_provenances = [
        torch.load(pair["language"], map_location="cpu", weights_only=True).get(
            "embedding_provenance"
        )
        for pair in paths.values()
    ]
    extra_provenance = {}
    if any(item is not None for item in embedding_provenances):
        if any(item != embedding_provenances[0] for item in embedding_provenances):
            raise ValueError("Checkpoints do not share the same embedding_provenance")
        extra_provenance["embedding_provenance"] = embedding_provenances[0]
    save_run_config(
        {
            **config,
            "section": args.section,
            "split_sha256": split_hash,
            "checkpoint_sha256": provenance,
            **extra_provenance,
        },
        output,
        repo_dir=REPO,
    )
    print(output, flush=True)
    started = perf_counter()
    if args.section in ("open", "all"):
        write_rows(output / "open_loop.csv", open_loop_rows(paths, config, root, normalizer))
        metrics = [
            json.loads((pair["language"].parent / "final_metrics.json").read_text(encoding="utf-8"))
            for pair in paths.values()
        ]
        (output / "training.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.section in ("closed", "all"):
        write_rows(
            output / "episodes.csv",
            closed_loop_rows(paths, config, normalizer, env_seeds, data_root=root),
        )
        probe_checkpoint = torch.load(
            paths[config["closed_loop"]["checkpoint_seed"]]["language"],
            map_location="cpu",
            weights_only=True,
        )
        if not probe_checkpoint["model_config"]["model"].get("text_embedding_dim"):
            write_rows(
                output / "invalid_probes.csv",
                closed_loop_rows(paths, config, normalizer, env_seeds, probes=True, data_root=root),
            )
    elapsed = perf_counter() - started
    (output / "wall_clock_seconds.txt").write_text(f"{elapsed:.6f}\n", encoding="utf-8")
    print(f"Completed {args.section} evaluation in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
