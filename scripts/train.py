"""Train a waypoint policy and evaluate its best checkpoint on v1 splits."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from hwil.config import resolve_data_root
from hwil.dataset import make_dataloaders
from hwil.language_dataset import LanguageWindowDataset
from hwil.open_loop import score_splits
from hwil.train import load_checkpoint, load_training_config, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to model YAML config")
    parser.add_argument(
        "--seed", required=True, type=int, help="Model initialization and loader seed"
    )
    parser.add_argument("--runs-dir", type=Path, help="Parent directory for new training runs")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Device for training")
    args = parser.parse_args()

    data_root = resolve_data_root()
    config = load_training_config(args.config, {"seed": args.seed})
    if args.device is not None:
        config["train"]["device"] = args.device
    model_type = config["model"]["type"]
    run_name = model_type
    if config["model"].get("language"):
        run_name = f"{model_type}_language_{config['data']['version']}"
    run_dir = (args.runs_dir or data_root / "runs") / run_name / f"seed{args.seed}"
    if run_dir.exists():
        raise FileExistsError(f"Training run already exists: {run_dir}")

    config["dataset"].update(batch_size=config["train"]["batch_size"], loader_seed=args.seed)
    torch.set_num_threads(config["train"]["num_threads"])
    loaders = make_dataloaders(config, data_root=data_root)
    dataset = loaders["train"].dataset
    normalizer = dataset.normalizer
    if isinstance(dataset, LanguageWindowDataset):
        config["model"].update(
            instruction_vocab_size=dataset.tokenizer.vocab_size,
            instruction_max_length=dataset.tokenizer.max_length,
        )
        config["language"]["annotations"] = dataset.language_config
    run_dir.mkdir(parents=True, exist_ok=False)

    started = perf_counter()
    path = train(
        config,
        loaders["train"],
        loaders["val"],
        normalizer,
        normalization_stats=normalizer.to_dict(),
        run_dir=run_dir,
        repo_dir=Path(__file__).resolve().parents[1],
    )
    train_seconds = perf_counter() - started
    model, checkpoint = load_checkpoint(path)
    model.to(config["train"].get("device", "cpu"))
    metrics = {
        "model": run_name,
        "seed": args.seed,
        "data_version": checkpoint["data_version"],
        "split_file_sha256": checkpoint["split_file_sha256"],
        "git": checkpoint["git"],
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_epoch": checkpoint["best_epoch"],
        "train_seconds": train_seconds,
        **score_splits(model, loaders, normalizer),
    }
    if "embedding_provenance" in checkpoint:
        metrics["embedding_provenance"] = checkpoint["embedding_provenance"]
    result = json.dumps(metrics, indent=2, allow_nan=False)
    pending = run_dir / "final_metrics.json.tmp"
    pending.write_text(result + "\n", encoding="utf-8")
    pending.replace(run_dir / "final_metrics.json")
    print(result)


if __name__ == "__main__":
    main()
