"""Benchmark batch-one CPU releases and score their ADE on the original test split."""

import argparse
import csv
import json
import platform
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter_ns, time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from hwil.config import Config, resolve_data_root
from hwil.dataset import WindowDataset, compute_file_sha256, load_episode_npz
from hwil.export import Predictor
from hwil.split import episode_file, load_split
from hwil.train import evaluate_policy

DEFAULT_REPORT = Path(__file__).resolve().parents[1] / "results" / "latency_v1.md"
PERCENTILES = (50, 95, 99)


def cpu_name() -> str:
    """Return a human-readable CPU model string for latency reports."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            label, _, value = line.partition(":")
            if label.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def load_test_data(
    predictor: Predictor, root: Path
) -> tuple[dict[str, np.ndarray], DataLoader, Config]:
    """Find the first safety-accepted test history and build the full test DataLoader."""
    directory = root / "datasets" / predictor.manifest["data_version"]
    split_path = directory / "splits" / "split.json"
    if compute_file_sha256(split_path) != predictor.manifest["split_file_sha256"]:
        raise ValueError("Release split hash does not match the test split")
    test_ids = load_split(split_path)["test"]
    dataset = WindowDataset.from_split(
        directory,
        test_ids,
        history_frames=predictor.history_frames,
        prediction_steps=predictor.prediction_steps,
        max_neighbors=predictor.max_neighbors,
        normalizer=predictor.normalizer,
    )

    def collate(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
        batch = default_collate(samples)
        if predictor.tokenizer is not None:
            shape = (len(samples), predictor.tokenizer.max_length)
            batch["instr_tokens"] = torch.zeros(shape, dtype=torch.long)
            batch["instr_mask"] = torch.zeros(shape, dtype=torch.bool)
        return batch

    # Keep the timed policy path fixed and include the controller on an accepted trajectory.
    skipped = 0
    for episode_id in test_ids:
        episode_path = episode_file(directory, episode_id)
        episode = load_episode_npz(episode_path)
        k = predictor.history_frames
        for end in range(k, len(episode["t"]) - predictor.prediction_steps + 1):
            history = {
                key: episode[key][end - k : end]
                for key in ("t", "ego", "neighbors", "neighbor_mask")
            }
            if predictor.predict(history, now=float(history["t"][-1])).accepted:
                replay = {
                    "replay_episode": episode_id
                    if isinstance(episode_id, str)
                    else episode_path.stem,
                    "replay_last_frame": end - 1,
                    "skipped_histories": skipped,
                }
                loader = DataLoader(
                    dataset,
                    batch_size=predictor.config["dataset"]["batch_size"],
                    collate_fn=collate,
                )
                return history, loader, replay
            skipped += 1
    raise ValueError("No test history passed SafetyLayer for latency measurement")


def measure(
    predictor: Predictor,
    history: dict[str, np.ndarray],
    warmup: int,
    calls: int,
    *,
    return_command: bool,
) -> dict[str, float]:
    """Time eager forward passes and end-to-end ``predict()`` calls, returning p50/p95/p99."""
    batch, _, _ = predictor.prepare_batch(history, now=history["t"][-1])
    samples = {"forward_ms": [], "predict_ms": [], "observation_age_ms": []}
    with torch.inference_mode():
        for iteration in range(warmup + calls):
            start = perf_counter_ns()
            predictor.model(batch)
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            if iteration >= warmup:
                samples["forward_ms"].append(elapsed_ms)

    replay = dict(history)
    offsets = history["t"] - history["t"][-1]
    for iteration in range(warmup + calls):
        # Replay one newly delivered simulator observation in the wall-clock domain.
        replay["t"] = offsets + time()
        start = perf_counter_ns()
        result = predictor.predict(replay, return_command=return_command)
        elapsed_ms = (perf_counter_ns() - start) / 1e6
        if not result.accepted:
            raise RuntimeError(f"Benchmark observation rejected: {result.reason} ({result.detail})")
        if iteration >= warmup:
            samples["predict_ms"].append(elapsed_ms)
            samples["observation_age_ms"].append(result.observation_age_s * 1000)

    return {
        f"{metric}_p{pct}": float(value)
        for metric, values in samples.items()
        for pct, value in zip(PERCENTILES, np.percentile(values, PERCENTILES), strict=True)
    }


def write_reports(rows: list[Config], report: Path) -> None:
    """Write the CSV latency measurements and Vietnamese Markdown summary table."""
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    first = rows[0]
    lines = [
        f"# Độ trễ suy luận trên CPU với dữ liệu {first['data_version']}",
        "",
        f"CPU {first['cpu']}. PyTorch {first['torch_version']}.",
        f"Mặc định PyTorch dùng {first['default_threads']} luồng trong tiến trình đo.",
        "Mỗi hàng dùng batch 1, "
        f"{first['warmup_calls']} lượt làm nóng và {first['timed_calls']} lượt đo cho mỗi phép đo.",
        "",
        "| Mô hình | Trọng số | Luồng | Phạm vi predict | Forward (ms) | predict (ms) | "
        "Tuổi quan sát (ms) | ADE test (m) |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        percentiles = [
            " / ".join(f"{row[f'{metric}_p{pct}']:.3f}" for pct in PERCENTILES)
            for metric in ("forward_ms", "predict_ms", "observation_age_ms")
        ]
        scope = "SafetyLayer + controller" if row["return_command"] else "SafetyLayer"
        lines.append(
            f"| {row['model_type']} | {row['precision']} | {row['threads']} | {scope} "
            f"| {' | '.join(percentiles)} | {row['test_ade_m']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Các cụm số theo thứ tự p50 / p95 / p99.",
            "`Forward` đo riêng lượt chạy PyTorch ở chế độ eager trên tensor đã chuẩn bị.",
            "`predict` gồm kiểm tra đầu vào, biến đổi tọa độ, chuẩn hóa, lượt chạy mô hình và",
            "đổi điểm dự đoán về mét, cùng với kiểm tra SafetyLayer.",
            "Nếu dùng `--return-command`, phép đo gồm cả controller và chuẩn hóa action.",
            "Tuổi quan sát được đo từ lúc đóng dấu thời gian của khung mô phỏng phát lại",
            "đến khi API đọc đồng hồ, trước khi chạy mô hình.",
            "Các lượt đo phát lại lịch sử đầu tiên được chấp nhận theo thứ tự tập test.",
            "CSV ghi episode, chỉ số khung cuối từ 0 và số lịch sử bị bỏ qua.",
            "Gói ngôn ngữ chạy với prefix rỗng trong cả phép đo độ trễ và ADE.",
            "",
            "ADE dùng tất cả cửa sổ của tập test theo phân chia gốc, đánh giá bằng các batch",
            "theo cấu hình bộ dữ liệu để giảm thời gian chạy. Bản qint8 dùng lượng tử hóa",
            "động với máy thực thi ghi trong CSV. MLP áp dụng cho mọi lớp tuyến tính, còn",
            "Transformer áp dụng cho các lớp tuyến tính bên ngoài encoder.",
            "",
            "Tái tạo các gói và chạy lại phép đo theo [hướng dẫn phát hành](../release/README.md).",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        type=Path,
        action="append",
        required=True,
        help="Release directory. Repeat to compare policies or precision.",
    )
    parser.add_argument(
        "--threads", type=int, nargs="+", help="Thread counts (default: 1 and torch default)"
    )
    parser.add_argument(
        "--warmup", type=int, default=100, help="Warm-up calls per timing measurement"
    )
    parser.add_argument("--calls", type=int, default=1000, help="Timed calls per measurement")
    parser.add_argument(
        "--return-command",
        action="store_true",
        help="Include the controller and normalized simulator action in predict timing",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT, help="Markdown report path")
    args = parser.parse_args()
    default_threads = torch.get_num_threads()
    thread_counts = list(dict.fromkeys(args.threads or [1, default_threads]))
    if args.calls < 1000 or args.warmup < 1 or min(thread_counts) < 1:
        parser.error("Require at least 1000 calls, a positive warm-up, and positive thread counts")

    cpu = cpu_name()
    rows = []
    for directory in args.release:
        torch.set_num_threads(thread_counts[0])
        predictor = Predictor(directory)
        history, loader, replay = load_test_data(predictor, resolve_data_root())
        scores = evaluate_policy(predictor.model, loader, predictor.normalizer)
        manifest = predictor.manifest
        for threads in thread_counts:
            torch.set_num_threads(threads)
            row = {
                "model_type": (
                    f"{manifest['model_type']}-language"
                    if predictor.tokenizer is not None
                    else manifest["model_type"]
                ),
                "precision": "qint8" if manifest["quantization"] else "fp32",
                "quantized_engine": manifest["quantized_engine"] or "",
                "cpu": cpu,
                "torch_version": str(torch.__version__),
                "threads": threads,
                "default_threads": default_threads,
                "warmup_calls": args.warmup,
                "timed_calls": args.calls,
                "data_version": manifest["data_version"],
                "split_file_sha256": manifest["split_file_sha256"],
                "checkpoint_git_commit": manifest["git_commit"],
                "test_windows": len(loader.dataset),
                "test_ade_m": scores["ade_m"],
                **measure(
                    predictor,
                    history,
                    args.warmup,
                    args.calls,
                    return_command=args.return_command,
                ),
                "return_command": args.return_command,
                **replay,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_reports(rows, args.out)


if __name__ == "__main__":
    main()
