"""Write the open-loop comparison table and learning curves for seeds 0, 1, and 2."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from matplotlib.figure import Figure

from hwil.config import Config, resolve_data_root
from hwil.dataset import load_dataset_config
from hwil.open_loop import score_constant_velocity

REPO_DIR = Path(__file__).resolve().parents[1]
MODELS = {"mlp": "MLP", "transformer": "Transformer nhân quả"}
SEEDS = (0, 1, 2)
ERROR_METRICS = ("val_ade_m", "val_fde_m", "test_ade_m", "test_fde_m")
TABLE_HEADERS = (
    "Mô hình",
    "ADE xác thực (m)",
    "FDE xác thực (m)",
    "ADE kiểm thử (m)",
    "FDE kiểm thử (m)",
    "Tham số",
    "Thời gian huấn luyện/lượt (s)",
    "Epoch tốt nhất",
)


def _read_runs(runs_dir: Path, model: str, version: str, split_hash: str) -> list[Config]:
    records = []
    for seed in SEEDS:
        path = runs_dir / model / f"seed{seed}" / "final_metrics.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        if (run["model"], run["seed"], run["data_version"], run["split_file_sha256"]) != (
            model,
            seed,
            version,
            split_hash,
        ):
            raise ValueError(f"Model, seed, data version, or split mismatch in {path}")
        records.append(run)
    if len({run["parameters"] for run in records}) != 1:
        raise ValueError(f"Inconsistent parameter counts for {model}")
    return records


def _summary_row(model: str, records: list[Config], *, trained: bool = True) -> Config:
    row = {
        "model": model,
        "seeds": len(records) if trained else 0,
        "parameters": records[0]["parameters"],
    }
    for key in ERROR_METRICS:
        values = [record[key] for record in records]
        row[f"{key}_mean"] = mean(values)
        row[f"{key}_std"] = stdev(values) if trained else None
    epochs = [record["best_epoch"] for record in records] if trained else []
    row["train_seconds_mean"] = (
        mean(record["train_seconds"] for record in records) if trained else None
    )
    row["best_epoch_mean"] = mean(epochs) if trained else None
    row["best_epoch_std"] = stdev(epochs) if trained else None
    return row


def _write_tables(output_dir: Path, version: str, split_hash: str, rows: list[Config]) -> None:
    csv_path = output_dir / f"open_loop_{version}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    def format_metric(row: Config, key: str, digits: int) -> str:
        average, spread = row[f"{key}_mean"], row[f"{key}_std"]
        if average is None:
            return "—"
        if spread is None:
            return f"{average:.{digits}f}"
        return f"{average:.{digits}f} ± {spread:.{digits}f}"

    labels = {"constant_velocity": "Vận tốc không đổi", **MODELS}
    lines = [
        f"# Đánh giá open-loop trên dữ liệu {version}",
        "",
        "Kết quả mô hình là trung bình ± độ lệch chuẩn mẫu qua ba seed 0, 1 và 2. "
        "Mốc vận tốc không đổi được tính một lần trên cùng hai tập dữ liệu. "
        "Thời gian bao gồm toàn bộ vòng huấn luyện, đánh giá xác thực và lưu checkpoint.",
        "",
        f"SHA-256 của `split.json` là `{split_hash}`.",
        "",
        "| " + " | ".join(TABLE_HEADERS) + " |",
        "| --- |" + " ---: |" * (len(TABLE_HEADERS) - 1),
    ]
    for row in rows:
        seconds = row["train_seconds_mean"]
        cells = [
            labels[row["model"]],
            *(format_metric(row, key, 4) for key in ERROR_METRICS),
            str(row["parameters"]),
            "—" if seconds is None else f"{seconds:.2f}",
            format_metric(row, "best_epoch", 2),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "[Đường cong ADE trên tập xác thực](figures/open_loop_curves.png)", ""])
    (output_dir / f"open_loop_{version}.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_curves(runs_dir: Path, output_dir: Path) -> None:
    figure = Figure(figsize=(8.4, 3.1), layout="constrained")
    axes = figure.subplots(ncols=2, sharex=True, sharey=True)
    colors = ("#006DAA", "#C24B00", "#237A42")
    for axis, (model, label) in zip(axes, MODELS.items(), strict=True):
        for seed, color in zip(SEEDS, colors, strict=True):
            path = runs_dir / model / f"seed{seed}" / "metrics.csv"
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            axis.plot(
                [int(row["epoch"]) for row in rows],
                [float(row["val_ade_m"]) for row in rows],
                color=color,
                linewidth=1.5,
                label=f"Seed {seed}",
            )
        axis.set_title(label)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("ADE trên tập xác thực (m)")
    axes[0].legend()
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures_dir / "open_loop_curves.png", dpi=140)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", type=Path, default=REPO_DIR / "configs/dataset_v1.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO_DIR / "results")
    args = parser.parse_args()

    data_root = resolve_data_root()
    config = load_dataset_config(args.dataset_config)
    version = config["data"]["version"]
    baseline, split_hash = score_constant_velocity(config, data_root)
    runs_dir = data_root / "runs"
    rows = [_summary_row("constant_velocity", [{**baseline, "parameters": 0}], trained=False)]
    for model in MODELS:
        records = _read_runs(runs_dir, model, version, split_hash)
        rows.append(_summary_row(model, records))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_tables(args.output_dir, version, split_hash, rows)
    _plot_curves(runs_dir, args.output_dir)


if __name__ == "__main__":
    main()
