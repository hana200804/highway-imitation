"""Render paired DAgger and Phase 5 BC results from measured artifacts."""

import csv
from pathlib import Path
from statistics import mean, stdev

import torch

from hwil.config import Config
from hwil.eval_report import summarize_episodes
from hwil.split import load_split

_METRICS = ("collision_pct", "distance_m", "mean_abs_jerk_mps3", "fallback_pct")
_FLOAT_FIELDS = ("distance_m", "mean_speed_mps", "mean_abs_jerk_mps3")
_INT_FIELDS = (
    "training_seed",
    "seed",
    "off_road_steps",
    "steps_survived",
    "fallback_count",
    "rejections",
    "safety_checks",
)


def _baseline_episodes(path: Path) -> list[Config]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [
            {
                "traffic": row["traffic"],
                "policy": row["policy"],
                "crashed": row["crashed"] == "True",
                **{key: float(row[key]) for key in _FLOAT_FIELDS},
                **{key: int(row[key]) for key in _INT_FIELDS},
            }
            for row in csv.DictReader(stream)
            if row["policy"] == "transformer"
        ]


def _number(mean_value: float, spread: float | None = None) -> str:
    return f"{mean_value:.2f}" if spread is None else f"{mean_value:.2f} ± {spread:.2f}"


def _pair_key(row: Config) -> tuple[str, int, int]:
    return (row["traffic"], row["training_seed"], row["seed"])


def _failure_rows(baseline: list[Config], final: list[Config]) -> list[str]:
    before = {_pair_key(row): row["crashed"] for row in baseline}
    after = {_pair_key(row): row["crashed"] for row in final}
    if len(before) != len(baseline) or len(after) != len(final) or before.keys() != after.keys():
        raise ValueError("Phase 5 and final DAgger rows must match one to one")

    def cells(keys: list[int]) -> str:
        return f"{len(keys)} ({', '.join(map(str, keys))})" if keys else "0"

    rows = []
    for traffic, train_seed in sorted(
        {(traffic, train) for traffic, train, _ in before},
        key=lambda pair: (pair[0] != "normal", pair[1]),
    ):
        keys = sorted(key for key in before if key[:2] == (traffic, train_seed))
        fixed = [key[2] for key in keys if before[key] and not after[key]]
        still = [key[2] for key in keys if before[key] and after[key]]
        new = sum(not before[key] and after[key] for key in keys)
        rows.append(f"| {traffic} | {train_seed} | {cells(fixed)} | {cells(still)} | {new} |")
    return rows


def _plot(rows: list[Config], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
    for axis, metric, title in zip(
        axes, ("collision_pct", "distance_m"), ("Va chạm (%)", "Quãng đường (m)"), strict=True
    ):
        for traffic, color in (("normal", "#177d82"), ("dense", "#bd673c")):
            data = [row for row in rows if row["traffic"] == traffic]
            baseline, iterations = data[0], data[1:]
            axis.axhline(baseline[f"{metric}_mean"], color=color, linestyle="--", alpha=0.7)
            axis.errorbar(
                [row["iteration"] for row in iterations],
                [row[f"{metric}_mean"] for row in iterations],
                yerr=[row[f"{metric}_std"] or 0 for row in iterations],
                color=color,
                marker="o",
                capsize=4,
                label=traffic,
            )
        axis.set_xticks(sorted({row["iteration"] for row in rows if row["iteration"]}))
        axis.set_xlabel("Vòng DAgger")
        axis.set_ylabel(title)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.2)
    axes[0].legend(title="Nét đứt là BC")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _render_markdown(
    provenance: Config,
    evaluation: Config,
    baseline: list[Config],
    summaries: list[Config],
    rows: list[Config],
) -> str:
    total = sum(item["seconds"] for item in summaries)
    start, count = evaluation["seed_start"], evaluation["episodes"]
    seeds = ", ".join(str(seed) for seed in evaluation["training_seeds"])
    lines = [
        "# Kết quả DAgger trên v1",
        "",
        f"Chạy từ commit `{provenance['git']['commit'][:7]}`. "
        f"Tổng thời gian các vòng là {total:.2f} s ({total / 60:.2f} phút).",
        f"Đánh giá mỗi cấu hình trên {count} seed môi trường `{start}`–`{start + count - 1}` "
        f"ở cả hai mật độ của Phase 5. BC và vòng cuối dùng seed huấn luyện {seeds}.",
        "Các vòng giữa dùng seed 0. Số sau dấu ± là độ lệch chuẩn mẫu giữa các seed huấn luyện.",
        "",
        "| Vòng | Mật độ | Beta | Episode thêm / tổng train | Cửa sổ thêm / tổng train | "
        "ADE val (m) | Va chạm (%) | Quãng đường (m) | Jerk (m/s³) | Fallback (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        iteration = row["iteration"] or "BC"
        ade = f"{row['val_ade_mean']:.4f}"
        if row["val_ade_std"] is not None:
            ade += f" ± {row['val_ade_std']:.4f}"
        metrics = " | ".join(_number(row[f"{key}_mean"], row[f"{key}_std"]) for key in _METRICS)
        lines.append(
            f"| {iteration} | {row['traffic']} | {row['beta']:g} | "
            f"{row['episodes_added']} / {row['train_episodes']} | "
            f"{row['windows_added']} / {row['train_windows']} | {ade} | {metrics} |"
        )
    lines.extend(
        [
            "",
            "![Va chạm và quãng đường theo vòng DAgger](figures/dagger_v1.png)",
            "",
            "| Vòng | Va chạm khi thu thập | Thu thập (s) | Huấn luyện (s) "
            "| Đánh giá (s) | Tổng (s) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        train_seconds = sum(row["seconds"] for row in summary["training"])
        lines.append(
            f"| {summary['iteration']} | {summary['counts']['crash_episodes']} | "
            f"{summary['collection_seconds']:.2f} | {train_seconds:.2f} | "
            f"{summary['evaluation_seconds']:.2f} | {summary['seconds']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Đối chiếu seed va chạm ở vòng cuối",
            "",
            "Mỗi cặp giữ nguyên mật độ, seed huấn luyện và seed môi trường.",
            "Một seed được tính là hết va chạm khi BC va chạm và vòng cuối không ghi nhận va chạm.",
            "",
            "| Mật độ | Seed huấn luyện | Hết va chạm (seed môi trường) | "
            "Vẫn va chạm (seed môi trường) | Va chạm mới |",
            "|---|---:|---|---|---:|",
            *_failure_rows(baseline, summaries[-1]["episodes"]),
            "",
        ]
    )
    return "\n".join(lines)


def write_dagger_report(
    data_root: Path, results_dir: Path, provenance: Config, summaries: list[Config]
) -> None:
    """Write the aggregate CSV, comparison plot, and Vietnamese Markdown report for DAgger."""
    config = provenance["config"]
    evaluation = provenance["evaluation"]["evaluation"]
    baseline = _baseline_episodes(data_root / config["dagger"]["baseline_episodes"])
    expected = {
        (traffic, train_seed, seed)
        for traffic in ("normal", "dense")
        for train_seed in evaluation["training_seeds"]
        for seed in range(
            evaluation["seed_start"], evaluation["seed_start"] + evaluation["episodes"]
        )
    }
    if {_pair_key(row) for row in baseline} != expected or len(baseline) != len(expected):
        raise ValueError("Phase 5 baseline does not contain the configured paired episodes")

    original_split = load_split(data_root / "datasets" / "v1" / "splits" / "split.json")
    baseline_ade = []
    for seed in evaluation["training_seeds"]:
        checkpoint = data_root / "runs" / "transformer" / f"seed{seed}" / "best.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        baseline_ade.append(payload["val_metrics"]["val_ade_m"])
    rows = []
    episodes_cumulative = len(original_split["train"])
    baseline_run = {
        "iteration": 0,
        "beta": 1.0,
        "episodes_added": 0,
        "train_episodes": episodes_cumulative,
        "windows_added": 0,
        "train_windows": summaries[0]["train_windows"] - summaries[0]["windows_added"],
        "val_ade_mean": mean(baseline_ade),
        "val_ade_std": stdev(baseline_ade),
        "collection_crashes": 0,
        "seconds": None,
    }
    phases = [(baseline_run, baseline)]
    for summary in summaries:
        counts = summary["counts"]
        episodes_cumulative += counts["kept"]
        values = [training["val_ade_m"] for training in summary["training"]]
        phases.append(
            (
                {
                    "iteration": summary["iteration"],
                    "beta": summary["beta"],
                    "episodes_added": counts["kept"],
                    "train_episodes": episodes_cumulative,
                    "windows_added": summary["windows_added"],
                    "train_windows": summary["train_windows"],
                    "val_ade_mean": mean(values),
                    "val_ade_std": stdev(values) if len(values) > 1 else None,
                    "collection_crashes": counts["crash_episodes"],
                    "seconds": summary["seconds"],
                },
                summary["episodes"],
            )
        )
    for fields, episodes in phases:
        for score in summarize_episodes(episodes):
            rows.append(
                {
                    **fields,
                    "traffic": score["traffic"],
                    "training_runs": score["training_runs"],
                    **{
                        f"{metric}_{key}": score[f"{metric}_{key}"]
                        for metric in _METRICS
                        for key in ("mean", "std")
                    },
                }
            )
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "dagger_v1.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, results_dir / "figures" / "dagger_v1.png")
    markdown = _render_markdown(provenance, evaluation, baseline, summaries, rows)
    (results_dir / "dagger_v1.md").write_text(markdown, encoding="utf-8")
