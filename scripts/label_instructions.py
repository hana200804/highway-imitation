"""Label every window in the existing episode split and fit a train-only tokenizer."""

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from hwil.config import Config, load_inherited_config, resolve_data_root, save_run_config
from hwil.dataset import (
    EGO_SPEED_INDEX,
    compute_file_sha256,
    load_dataset_config,
    load_episode_npz,
    verified_window_indices,
)
from hwil.language import (
    Instruction,
    LabelThresholds,
    LabelWindow,
    WordTokenizer,
    label_instruction,
    sample_paraphrase,
)
from hwil.split import SPLIT_NAMES, EpisodeId, episode_file, load_split, parse_episode_int_id

REPO_ROOT = Path(__file__).resolve().parents[1]


def label_split(
    dataset_dir: Path,
    episode_ids: Sequence[EpisodeId],
    history_frames: int,
    prediction_steps: int,
    thresholds: LabelThresholds,
    paraphrases: Mapping[Instruction, Sequence[str]],
    rng: Random,
    out_path: Path,
) -> Counter[Instruction]:
    """Write labels keyed by the same integer episode ID and frame t as WindowDataset."""
    episodes, anchors, labels, texts = [], [], [], []
    counts: Counter[Instruction] = Counter()
    for episode_id in episode_ids:
        numeric_id = parse_episode_int_id(episode_id)
        episode = load_episode_npz(episode_file(dataset_dir, episode_id), load_pixels=False)
        lanes = episode["ego_lane_index"]
        speeds = episode["ego"][:, EGO_SPEED_INDEX]
        indices, _, future = verified_window_indices(len(speeds), history_frames, prediction_steps)
        for t, last in zip(indices, future[:, -1], strict=True):
            window = LabelWindow(lanes[t : last + 1], speeds[t : last + 1])
            instruction = label_instruction(window, thresholds)
            episodes.append(numeric_id)
            anchors.append(t)
            labels.append(instruction.value)
            texts.append(sample_paraphrase(instruction, paraphrases, rng))
            counts[instruction] += 1

    np.savez_compressed(
        out_path,
        episode_id=np.asarray(episodes, dtype=np.int64),
        t=np.asarray(anchors, dtype=np.int64),
        instruction=np.asarray(labels, dtype=np.str_),
        text=np.asarray(texts, dtype=np.str_),
    )
    return counts


def distribution_markdown(
    distributions: Mapping[str, Counter[Instruction]],
    version: str,
    history_frames: int,
    prediction_steps: int,
    split_sha256: str,
    config_path: Path,
) -> str:
    """Format the Vietnamese Markdown table of per-split instruction counts."""
    totals = [distributions[name].total() for name in SPLIT_NAMES]
    rows = []
    for instruction in Instruction:
        counts = [distributions[name][instruction] for name in SPLIT_NAMES]
        rows.append(f"| `{instruction.value}` | {' | '.join(map(str, counts))} | {sum(counts)} |")
    rows.append(f"| **Tổng** | {' | '.join(map(str, totals))} | {sum(totals)} |")
    train = distributions["train"]
    keep_rate = train[Instruction.KEEP_LANE] / train.total() if train.total() else 0.0
    keep_rate_text = f"{keep_rate:.2%}".replace(".", ",")

    return "\n".join(
        [
            f"# Phân bố nhãn chỉ dẫn trên dữ liệu {version}",
            "",
            "Số cửa sổ theo phân chia episode hiện có, "
            f"với K={history_frames} và N={prediction_steps}.",
            f"SHA-256 của `split.json` là `{split_sha256}`.",
            "",
            "| Nhãn | Train | Val | Test | Tổng |",
            "|---|---:|---:|---:|---:|",
            *rows,
            "",
            "Tập train và val dùng cách diễn đạt từ nhóm train. Tập test dùng cách diễn đạt",
            "giữ lại. Từ vựng chỉ được xây dựng từ nhóm train.",
            "",
            f"Nhãn `KEEP_LANE` chiếm {keep_rate_text} số cửa sổ train.",
            "Ở Phase 7B, có thể thử lấy mẫu theo lớp trên train với trọng số nghịch đảo",
            "căn bậc hai của tần suất. Giữ nguyên phân bố val/test và báo cáo kết quả theo",
            "từng lớp để thấy rõ hiệu quả đối với các thao tác hiếm.",
            "",
            "Tạo lại bảng từ thư mục gốc của dự án sau khi đặt `HWIL_DATA_ROOT`.",
            "",
            "```sh",
            f".venv/bin/python scripts/label_instructions.py --config {config_path.as_posix()}",
            "```",
            "",
        ]
    )


def label_dataset(config_path: Path, data_root: Path, report_path: Path | None = None) -> Config:
    """Label all splits atomically, fit the train-only tokenizer, and write the summary report."""
    started = perf_counter()
    config = load_inherited_config(config_path)
    dataset_config = load_dataset_config(config_path.parent / config["dataset_config"])
    version = dataset_config["data"]["version"]
    report_path = report_path or REPO_ROOT / "results" / f"language_{version}_labels.md"
    history = dataset_config["sequence"]["history_frames"]
    horizon = dataset_config["sequence"]["prediction_steps"]
    thresholds = LabelThresholds(**config["labelling"])
    dataset_dir = data_root / "datasets" / version
    split_path = dataset_dir / "splits" / "split.json"
    split = load_split(split_path, dataset_dir=dataset_dir)
    split_sha256 = compute_file_sha256(split_path)

    train = config["paraphrases"]["train"]
    held_out = config["paraphrases"]["held_out"]
    tokenizer = WordTokenizer.fit(train, **config["tokenizer"])
    rng = Random(config["seed"])
    output_dir = dataset_dir / "language"
    output_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        staging = Path(temp_dir)
        distributions = {
            name: label_split(
                dataset_dir,
                split[name],
                history,
                horizon,
                thresholds,
                held_out if name == "test" else train,
                rng,
                staging / f"{name}.npz",
            )
            for name in SPLIT_NAMES
        }
        tokenizer.save(staging / "tokenizer.json")
        save_run_config(
            {
                **config,
                "data_version": version,
                "sequence": dataset_config["sequence"],
                "split_file_sha256": split_sha256,
            },
            staging,
            repo_dir=REPO_ROOT,
        )
        for path in staging.iterdir():
            path.replace(output_dir / path.name)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        distribution_markdown(distributions, version, history, horizon, split_sha256, config_path),
        encoding="utf-8",
    )
    return {
        "data_version": version,
        "output_dir": str(output_dir),
        "report": str(report_path),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "counts": {
            name: {instruction.value: counts[instruction] for instruction in Instruction}
            for name, counts in distributions.items()
        },
        "wall_clock_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to language YAML config")
    parser.add_argument("--report-path", type=Path, help="Write the label distribution here")
    args = parser.parse_args()
    print(json.dumps(label_dataset(args.config, resolve_data_root(), args.report_path), indent=2))


if __name__ == "__main__":
    main()
