"""Summarize saved open-loop and closed-loop instruction measurements."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, stdev

from hwil.config import Config, load_config
from hwil.eval_report import exact_mcnemar
from hwil.language import ABLATIONS, Instruction

LABELS = [label.value for label in Instruction]
MODES = {
    "correct": "Lệnh đúng",
    "random": "Lệnh khác ngẫu nhiên",
    "empty": "Prefix rỗng",
    "no_language": "Transformer Phase 4",
}


def read_rows(path: Path) -> list[Config]:
    """Read a UTF-8 CSV file into a list of row dictionaries."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_open(rows: list[Config], seeds: list[int]) -> list[Config]:
    """Aggregate open-loop ADE/FDE mean and sample std across training seeds."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["mode"], row["label"]].append(row)
    output = []
    for (split, mode, label), group in groups.items():
        counts = {int(row["count"]) for row in group}
        if len(counts) != 1 or sorted(int(row["training_seed"]) for row in group) != sorted(seeds):
            raise ValueError(f"Unequal split or missing seeds for {split}, {mode}, {label}")
        metrics = {name: [float(row[name]) for row in group] for name in ("ade_m", "fde_m")}
        output.append(
            {
                "scope": "open_loop",
                "split": split,
                "mode": mode,
                "label": label,
                "count": counts.pop(),
                **{
                    f"{name}_{stat}": fn(values)
                    for name, values in metrics.items()
                    for stat, fn in (("mean", mean), ("std", stdev))
                },
            }
        )
    return output


def summarize_closed(rows: list[Config], config: Config) -> list[Config]:
    """Verify paired requests across ablations and compute closed-loop following and crash rates."""
    start, count = (config["evaluation"][key] for key in ("seed_start", "episodes"))
    expected = list(range(start, start + count))
    output = []
    requests = {}
    for mode in ABLATIONS:
        group = sorted(
            (row for row in rows if row["mode"] == mode), key=lambda row: int(row["seed"])
        )
        if [int(row["seed"]) for row in group] != expected:
            raise ValueError(f"Missing or duplicated closed-loop seeds for {mode}")
        for row in group:
            seed = row["seed"]
            request = row["instruction_text"], row["instruction_step"], row["instruction_reason"]
            if requests.setdefault(seed, request) != request:
                raise ValueError(f"Ablations did not receive the same request for seed {seed}")
        for label in ["all", "maneuvers", *LABELS]:
            if label == "all":
                selected = group
            elif label == "maneuvers":
                selected = [row for row in group if row["requested_instruction"] in LABELS[1:]]
            else:
                selected = [row for row in group if row["requested_instruction"] == label]
            accepted = sum(row["instruction_accepted"] == "True" for row in selected)
            followed = sum(row["followed"] == "True" for row in selected)
            collisions = sum(row["crashed"] == "True" for row in selected)
            rejected = sum(
                row["instruction_accepted"] == "False" and bool(row["instruction_step"])
                for row in selected
            )
            output.append(
                {
                    "scope": "closed_loop",
                    "mode": mode,
                    "label": label,
                    "count": len(selected),
                    "accepted": accepted,
                    "followed": followed,
                    "rejected": rejected,
                    "unissued": sum(not row["instruction_step"] for row in selected),
                    "following_pct": 100 * followed / accepted if accepted else None,
                    "collisions": collisions,
                    "collision_pct": 100 * collisions / len(selected) if selected else None,
                }
            )
        reasons = Counter(
            row["instruction_reason"]
            for row in group
            if row["instruction_accepted"] == "False" and row["instruction_step"]
        )
        output.extend(
            {"scope": "rejections", "mode": mode, "reason": reason, "count": value}
            for reason, value in sorted(reasons.items())
        )
    return output


def mcnemar_maneuvers(rows: list[Config]) -> list[Config]:
    """Compare accepted maneuver responses paired by environment seed."""
    outcomes = {mode: {} for mode in ("correct", "random", "empty")}
    for row in rows:
        mode = row["mode"]
        if (
            mode in outcomes
            and row["requested_instruction"] in LABELS[1:]
            and row["instruction_accepted"] == "True"
        ):
            outcomes[mode][int(row["seed"])] = row["followed"] == "True"

    comparisons = []
    correct = outcomes["correct"]
    for mode in ("random", "empty"):
        alternative = outcomes[mode]
        if correct.keys() != alternative.keys():
            raise ValueError(f"Accepted maneuver seeds differ between correct and {mode}")
        correct_only = sum(correct[seed] and not alternative[seed] for seed in correct)
        alternative_only = sum(alternative[seed] and not correct[seed] for seed in correct)
        comparisons.append(
            {
                "scope": "mcnemar",
                "mode": mode,
                "label": "maneuvers",
                "count": len(correct),
                "correct_only": correct_only,
                "alternative_only": alternative_only,
                "p_value": exact_mcnemar(correct_only, alternative_only) if correct else None,
            }
        )
    return comparisons


def plot(
    open_rows: list[Config], closed_rows: list[Config], output: Path, mode_names: dict[str, str]
) -> None:
    """Render side-by-side open-loop ADE and closed-loop following bar charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), layout="constrained")
    colors = ("#167278", "#bc5f39", "#8d7eb0", "#626a74")
    plotted = [row for row in open_rows if row["split"] == "test"]
    for i, (mode, color) in enumerate(zip(ABLATIONS, colors, strict=True)):
        x = [j + (i - 1.5) * 0.20 for j in range(len(LABELS))]
        values = {row["label"]: row for row in plotted if row["mode"] == mode}
        axes[0].bar(
            x,
            [values.get(label, {}).get("ade_m_mean", float("nan")) for label in LABELS],
            yerr=[values.get(label, {}).get("ade_m_std", float("nan")) for label in LABELS],
            width=0.19,
            color=color,
            capsize=2,
            label=mode_names[mode],
        )
        values = {
            row["label"]: row
            for row in closed_rows
            if row["mode"] == mode and "following_pct" in row
        }
        closed_y = [values[label]["following_pct"] for label in LABELS]
        axes[1].bar(
            x,
            [value if value is not None else float("nan") for value in closed_y],
            width=0.19,
            color=color,
        )
    for ax in axes:
        ax.set_xticks(
            range(len(LABELS)), ["Giữ làn", "Sang trái", "Sang phải", "Tăng tốc", "Giảm tốc"]
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_title("Open-loop oracle-conditioned trên tập test")
    axes[0].set_ylabel("ADE (m)")
    axes[1].set_title("Closed-loop trên 100 seed môi trường")
    axes[1].set_ylabel("Tuân thủ (% lệnh hợp lệ)")
    axes[1].set_ylim(0, 105)
    axes[0].legend(fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def closed_measurements(
    first: Path, tail: Path | None
) -> tuple[Config, list[Config], list[Config], str]:
    """Load closed-loop episodes and probes, optionally merging a resumed tail run."""
    snapshot = load_config(first / "config.yaml")
    rows = read_rows(first / "episodes.csv")
    first_commit = snapshot["git"]["commit"][:7]
    if tail is None:
        seconds = float((first / "wall_clock_seconds.txt").read_text())
        note = f"Closed-loop dùng commit `{first_commit}` và mất {seconds:.2f} s."
        return snapshot, rows, read_rows(first / "invalid_probes.csv"), note

    tail_snapshot = load_config(tail / "config.yaml")
    config, tail_config = snapshot["config"], tail_snapshot["config"]
    shared_keys = (
        "split_sha256",
        "checkpoint_sha256",
        "ablation_seed",
        "closed_loop",
        "sequence",
        "traffic_envs",
        "controller",
        "safety",
        "learned_action",
    )
    if any(config[key] != tail_config[key] for key in shared_keys):
        raise ValueError("Closed-loop parts must use the same evaluation settings and checkpoints")
    start, length = (config["evaluation"][key] for key in ("seed_start", "episodes"))
    cutoff, tail_length = (tail_config["evaluation"][key] for key in ("seed_start", "episodes"))
    if (
        not start < cutoff < start + length
        or cutoff + tail_length != start + length
        or (cutoff - start) % len(LABELS)
    ):
        raise ValueError("Tail must finish the original seed range and preserve command rotation")
    tail_rows = read_rows(tail / "episodes.csv")
    if any(not cutoff <= int(row["seed"]) < start + length for row in tail_rows):
        raise ValueError("Tail contains a seed outside its configured range")
    rows = [row for row in rows if row["seed"] and int(row["seed"]) < cutoff] + tail_rows
    timestamp = first.name.rsplit("_", 1)[-1]
    started = datetime.strptime(timestamp, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)
    finished = (tail / "wall_clock_seconds.txt").stat().st_mtime
    seconds = finished - started.timestamp()
    tail_commit = tail_snapshot["git"]["commit"][:7]
    note = (
        f"Closed-loop dùng seed `{start}`–`{cutoff - 1}` từ commit `{first_commit}` "
        f"và seed `{cutoff}`–`{start + length - 1}` từ commit `{tail_commit}`. "
        f"Tổng thời gian từ khi bắt đầu phần đầu tới khi hoàn tất phần sau là {seconds:.2f} s, "
        "gồm các tình huống thử từ chối và thời gian hai phần chạy đồng thời."
    )
    return snapshot, rows, read_rows(tail / "invalid_probes.csv"), note


def write_report(
    open_run: Path, closed_run: Path, output: Path, closed_tail: Path | None = None
) -> None:
    """Write the aggregate language CSV, Vietnamese Markdown report, and summary figure."""
    open_snapshot = load_config(open_run / "config.yaml")
    snapshot, episodes, probe_rows, closed_note = closed_measurements(closed_run, closed_tail)
    config = snapshot["config"]
    closed = config["closed_loop"]
    version = config["data"]["version"]
    artifact = f"language_{version}"
    model = config.get("model_type", "transformer")
    model_name, baseline = (
        ("Pixel CNN có tốc độ ego", "CNN có tốc độ ego (EXP-23)")
        if model == "pixels_speed"
        else ("Transformer", "Transformer Phase 4")
    )
    mode_names = {**MODES, "no_language": baseline}
    guide = "language.md"
    if model == "pixels_speed":
        mode_names["empty"] = "Lệnh rỗng"
        guide = "colab-phase10.md#exp-24--điều-kiện-hóa-policy-ảnh-bằng-chỉ-dẫn"
    open_config = open_snapshot["config"]
    if (
        config["split_sha256"] != open_config["split_sha256"]
        or config["checkpoint_sha256"][closed["checkpoint_seed"]]
        != open_config["checkpoint_sha256"][closed["checkpoint_seed"]]
    ):
        raise ValueError("Open and closed loop used different data or closed-loop checkpoints")
    training = json.loads((open_run / "training.json").read_text(encoding="utf-8"))
    training_rows = [
        {
            "scope": "training",
            "training_seed": row["seed"],
            "best_epoch": row["best_epoch"],
            "train_seconds": row["train_seconds"],
            "training_commit": row["git"]["commit"],
        }
        for row in training
    ]
    open_rows = summarize_open(read_rows(open_run / "open_loop.csv"), open_config["training_seeds"])
    closed_rows = summarize_closed(episodes, config)
    paired = mcnemar_maneuvers(episodes)
    probes = [
        {
            "scope": "rejection_probe",
            "mode": row["mode"],
            "reason": row["instruction_reason"],
            "input_instruction": row["input_instruction"],
            "count": 1,
        }
        for row in probe_rows
    ]
    rows = training_rows + open_rows + closed_rows + paired + probes
    fields = list(dict.fromkeys(key for row in rows for key in row))
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{artifact}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    open_time = float((open_run / "wall_clock_seconds.txt").read_text())
    open_commit = open_snapshot["git"]["commit"][:7]
    lines = [
        f"# Đánh giá {model_name} có điều kiện ngôn ngữ trên {version}",
        "",
        f"Huấn luyện Behavior Cloning trên dữ liệu chuyên gia {version} với ba seed `0`, `1`, `2`. "
        f"Đối chứng dùng checkpoint {baseline} cùng seed và cùng thống kê chuẩn hóa. "
        "Tất cả kết quả trong bảng đều từ mô phỏng.",
        "",
        f"Open-loop dùng commit `{open_commit}` và mất {open_time:.2f} s. {closed_note}",
        "",
        "| Seed huấn luyện | Commit | Epoch tốt nhất | Giây trên CPU |",
        "|---:|---|---:|---:|",
    ]
    for row in training_rows:
        lines.append(
            f"| {row['training_seed']} | `{row['training_commit'][:7]}` | {row['best_epoch']} | "
            f"{row['train_seconds']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Open-loop (oracle-conditioned)",
            "",
            "Các chế độ dùng cùng cửa sổ và mục tiêu. Test dùng cách diễn đạt giữ lại. "
            "Lệnh đúng được suy ra từ quỹ đạo chuyên gia tương lai, nên số đo có điều kiện oracle. "
            "Mỗi lệnh ngẫu nhiên thuộc lớp khác nhãn gốc. "
            "Bảng ghi trung bình ± độ lệch chuẩn mẫu qua ba seed. "
            "Nhóm `maneuvers` gộp các cửa sổ đổi làn và đổi tốc độ. CSV có cả tập val.",
            "",
            "| Chế độ | Nhãn gốc | Cửa sổ mỗi seed | ADE (m) | FDE (m) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in open_rows:
        if row["split"] == "test":
            lines.append(
                f"| {mode_names[row['mode']]} | `{row['label']}` | {row['count']} | "
                f"{row['ade_m_mean']:.4f} ± {row['ade_m_std']:.4f} | "
                f"{row['fde_m_mean']:.4f} ± {row['fde_m_std']:.4f} |"
            )
    response_s = closed["response_steps"] * config["sequence"]["dt"]
    start = config["evaluation"]["seed_start"]
    end = start + config["evaluation"]["episodes"] - 1
    lines.extend(
        [
            "",
            "## Closed-loop",
            "",
            f"{len(episodes)} episode ở mật độ `normal`, ghép theo seed `{start}`–`{end}` "
            f"và dùng checkpoint seed `{closed['checkpoint_seed']}`. Mỗi episode dài tối đa "
            f"{closed['duration_s']:g} s. Lệnh đến ở lần suy luận đầu, sau khi đủ lịch sử. "
            f"Cửa sổ phản hồi dài {response_s:g} s và ngưỡng thay đổi tốc độ là "
            f"{closed['speed_delta_mps']:g} m/s. Mẫu số tuân thủ là số lệnh đã được chấp nhận. "
            "Mẫu số va chạm là số episode của nhóm.",
            "",
            "| Chế độ | Lệnh yêu cầu | Episode | Đã theo / hợp lệ | Tuân thủ (%) | Va chạm (%) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in closed_rows:
        if row["scope"] == "closed_loop":
            pct = [
                f"{row[key]:.2f}" if row[key] is not None else "—"
                for key in ("following_pct", "collision_pct")
            ]
            lines.append(
                f"| {mode_names[row['mode']]} | `{row['label']}` | {row['count']} | "
                f"{row['followed']}/{row['accepted']} | {pct[0]} | {pct[1]} |"
            )
    lines.extend(["", "| Chế độ | Từ chối | Episode chưa phát lệnh |", "|---|---:|---:|"])
    for row in closed_rows:
        if row["scope"] == "closed_loop" and row["label"] == "all":
            lines.append(f"| {mode_names[row['mode']]} | {row['rejected']} | {row['unissued']} |")
    lines.extend(
        [
            "",
            "Kiểm định McNemar chính xác hai phía trên các cặp thao tác hợp lệ.",
            "",
            "| So lệnh đúng với | Số cặp | Chỉ lệnh đúng đạt | Chỉ đối chứng đạt | p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in paired:
        p = f"{row['p_value']:.4g}" if row["p_value"] is not None else "—"
        lines.append(
            f"| {mode_names[row['mode']]} | {row['count']} | "
            f"{row['correct_only']} | {row['alternative_only']} | {p} |"
        )
    lines.extend(
        [
            "",
            "Thử các lệnh không hợp lệ trong những tình huống mô phỏng riêng.",
            "",
            "| Mã từ chối | Lệnh vào mô hình | Số lần |",
            "|---|---|---:|",
        ]
    )
    for row in probes:
        lines.append(f"| `{row['reason']}` | `{row['input_instruction']}` | {row['count']} |")
    lines.extend(
        [
            "",
            f"[CSV đầy đủ]({artifact}.csv) · [Cách chạy lại](../docs/{guide})",
            "",
            f"![ADE theo lớp và tỷ lệ tuân thủ trong mô phỏng](figures/{artifact}.png)",
            "",
        ]
    )
    (output / f"{artifact}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    plot(open_rows, closed_rows, output / "figures" / f"{artifact}.png", mode_names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-run", required=True, type=Path)
    parser.add_argument("--closed-run", required=True, type=Path)
    parser.add_argument("--closed-tail", type=Path, help="Completed tail of a split rollout run")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    write_report(args.open_run, args.closed_run, args.results_dir, args.closed_tail)


if __name__ == "__main__":
    main()
