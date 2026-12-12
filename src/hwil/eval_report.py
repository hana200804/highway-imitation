"""Aggregate episode metrics by training seed and render the evaluation reports."""

import csv
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean, stdev

from hwil.config import Config

POLICIES = ("expert", "mlp", "transformer")
METRIC_LABELS = {
    "collision_pct": "Va chạm (%)",
    "distance_m": "Quãng đường (m)",
    "mean_speed_mps": "Vận tốc (m/s)",
    "mean_abs_jerk_mps3": "Độ lớn jerk (m/s³)",
    "off_road_pct": "Ngoài đường (%)",
    "fallback_pct": "Fallback (%)",
    "rejection_pct": "Từ chối (%)",
}
DISPLAY_NAMES = {
    "expert": "Expert",
    "mlp": "MLP",
    "transformer": "Transformer",
    "pixels": "Pixel CNN",
    "pixels_speed": "Pixel CNN + tốc độ",
}


def exact_mcnemar(wins: int, losses: int) -> float:
    """Return the two-sided exact McNemar p-value for the discordant pairs."""
    if wins < 0 or losses < 0:
        raise ValueError("McNemar counts must be nonnegative")
    discordant = wins + losses
    tail = sum(comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def match_cases(reference: dict[int, dict], candidate: dict[int, dict]) -> None:
    """Verify two arms evaluated the same environment seeds and instruction requests."""
    if reference.keys() != candidate.keys():
        raise ValueError("Compared arms must use the same environment seeds")
    fields = ("training_seed", "instruction_text", "requested_instruction", "instruction_accepted")
    for seed, row in reference.items():
        if any(row[field] != candidate[seed][field] for field in fields):
            raise ValueError(f"Compared arms use different requests on environment seed {seed}")


def _score_run(rows: list[Config]) -> Config:
    return {
        "collision_pct": 100 * mean(row["crashed"] for row in rows),
        "distance_m": mean(row["distance_m"] for row in rows),
        "mean_speed_mps": mean(row["mean_speed_mps"] for row in rows),
        "mean_abs_jerk_mps3": mean(row["mean_abs_jerk_mps3"] for row in rows),
        "off_road_pct": 100 * mean(row["off_road_steps"] / row["steps_survived"] for row in rows),
        "fallback_pct": 100 * mean(row["fallback_count"] / row["steps_survived"] for row in rows),
        "rejection_pct": 100
        * mean(
            row["rejections"] / row["safety_checks"] if row["safety_checks"] else 0 for row in rows
        ),
    }


def summarize_episodes(episodes: list[Config]) -> list[Config]:
    """Average episodes within each training seed, then summarize across training seeds."""
    runs = defaultdict(list)
    for row in episodes:
        runs[row["traffic"], row["policy"], row["training_seed"]].append(row)

    groups = defaultdict(list)
    for (traffic, policy, _), rows in runs.items():
        groups[traffic, policy].append(_score_run(rows))

    summary = []
    policy_order = tuple(DISPLAY_NAMES)
    for (traffic, policy), scores in sorted(
        groups.items(), key=lambda item: (item[0][0] != "normal", policy_order.index(item[0][1]))
    ):
        row = {"traffic": traffic, "policy": policy, "training_runs": len(scores)}
        for metric in METRIC_LABELS:
            values = [score[metric] for score in scores]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        summary.append(row)
    return summary


def _plot(summary: list[Config], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policies = [name for name in DISPLAY_NAMES if any(row["policy"] == name for row in summary)]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), layout="constrained")
    for ax, metric in zip(axes, ("collision_pct", "distance_m"), strict=True):
        for traffic, offset, color in (("normal", -0.18, "#247477"), ("dense", 0.18, "#bd673c")):
            rows = [row for row in summary if row["traffic"] == traffic]
            ax.bar(
                [policies.index(row["policy"]) + offset for row in rows],
                [row[f"{metric}_mean"] for row in rows],
                yerr=[row[f"{metric}_std"] or 0.0 for row in rows],
                width=0.34,
                capsize=3,
                color=color,
                label=traffic,
            )
        ax.set_xticks(range(len(policies)), [DISPLAY_NAMES[policy] for policy in policies])
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(
    episodes: list[Config], results_dir: Path, config: Config, commit: str, seconds: float
) -> None:
    """Write the small aggregate CSV, Vietnamese Markdown table, and PNG."""
    summary = summarize_episodes(episodes)
    version = config["data"]["version"]
    report = f"closed_loop_{version}"
    policies = {row["policy"] for row in summary}
    if policies != set(POLICIES):
        report += "_" + "-".join(sorted(policies))
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / f"{report}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    evaluation = config["evaluation"]
    start, count = evaluation["seed_start"], evaluation["episodes"]
    traffic = " và ".join(
        f"`{name}` {env['config']['vehicles_count']} xe nền, mật độ "
        f"{env['config']['vehicles_density']}"
        for name, env in config["traffic_envs"].items()
    )
    training_seeds = ", ".join(map(str, evaluation["training_seeds"]))
    lines = [
        f"# Đánh giá closed-loop {version}",
        "",
        f"Mỗi lượt dùng {count} seed môi trường (`{start}`–`{start + count - 1}`). "
        f"Seed huấn luyện của mỗi mô hình là {training_seeds}. "
        f"Tổng cộng {len(episodes)} episode trong {seconds:.2f} s "
        f"với {evaluation['workers']} tiến trình (commit `{commit[:7]}`).",
        "",
        f"Cấu hình giao thông gồm {traffic}. Trung bình từng lượt tính trên các episode "
        "cùng seed huấn luyện, sau đó lấy trung bình ± độ lệch chuẩn mẫu giữa các lượt. "
        "Expert có một lượt chạy.",
        "",
        "| Mật độ | Chính sách | " + " | ".join(METRIC_LABELS.values()) + " |",
        "|---|---|" + "---:|" * len(METRIC_LABELS),
    ]
    for row in summary:
        cells = [row["traffic"], DISPLAY_NAMES[row["policy"]]]
        for metric in METRIC_LABELS:
            value, spread = row[f"{metric}_mean"], row[f"{metric}_std"]
            cells.append(f"{value:.2f}" if spread is None else f"{value:.2f} ± {spread:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Tỷ lệ va chạm tính theo episode. Tỷ lệ ngoài đường và fallback lấy số bước "
            "tương ứng chia cho số bước đã chạy trong từng episode, kể cả bước kết thúc. "
            "Tỷ lệ từ chối lấy số dự đoán bị từ chối chia cho số lần kiểm tra "
            "(quy ước 0% nếu chưa có dự đoán). Số bước khởi động được ghi riêng. "
            "Expert điều khiển trực tiếp bằng IDM/MOBIL nên có 0 fallback và 0 lần từ chối.",
            "",
            "Jerk là trị tuyệt đối của sai phân gia tốc điều khiển đã áp dụng giữa hai "
            "bước liên tiếp, chia cho thời gian mỗi bước. Quãng đường là tổng dịch chuyển "
            "Euclid giữa các vị trí xe ego ở tần số ra quyết định.",
            "",
            f"![Tỷ lệ va chạm và quãng đường theo mật độ](figures/{report}.png)",
            "",
        ]
    )
    (results_dir / f"{report}.md").write_text("\n".join(lines), encoding="utf-8")
    _plot(summary, results_dir / "figures" / f"{report}.png")
