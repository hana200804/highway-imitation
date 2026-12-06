"""Benchmark batch-one CPU releases and score their ADE on the original test split."""

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns, time

import numpy as np
import torch
from torch.utils.data import DataLoader

from hwil.config import Config, resolve_data_root
from hwil.dataset import WindowDataset, compute_file_sha256, load_episode_npz, parse_episode_int_id
from hwil.export import Predictor
from hwil.split import load_split
from hwil.train import evaluate_policy

DEFAULT_REPORT = Path(__file__).resolve().parents[1] / "results" / "latency_v1.md"
PERCENTILES = (50, 95, 99)


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            label, _, value = line.partition(":")
            if label.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def load_test_data(predictor: Predictor, root: Path) -> tuple[dict[str, np.ndarray], DataLoader]:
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
    first = test_ids[0]
    stem = first if isinstance(first, str) else f"episode_{parse_episode_int_id(first):06d}"
    episode = load_episode_npz(directory / f"{stem}.npz")
    history = {
        key: episode[key][: predictor.history_frames]
        for key in ("t", "ego", "neighbors", "neighbor_mask")
    }
    loader = DataLoader(dataset, batch_size=predictor.config["dataset"]["batch_size"])
    return history, loader


def measure(
    predictor: Predictor, history: dict[str, np.ndarray], warmup: int, calls: int
) -> dict[str, float]:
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
        result = predictor.predict(replay)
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
        "| Mô hình | Trọng số | Luồng | Forward (ms) | predict (ms) | Tuổi quan sát (ms) | "
        "ADE test (m) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        percentiles = [
            " / ".join(f"{row[f'{metric}_p{pct}']:.3f}" for pct in PERCENTILES)
            for metric in ("forward_ms", "predict_ms", "observation_age_ms")
        ]
        lines.append(
            f"| {row['model_type']} | {row['precision']} | {row['threads']} "
            f"| {' | '.join(percentiles)} | {row['test_ade_m']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Các cụm số theo thứ tự p50 / p95 / p99.",
            "`Forward` đo riêng lượt chạy PyTorch ở chế độ eager trên tensor đã chuẩn bị.",
            "`predict` gồm kiểm tra đầu vào, biến đổi tọa độ, chuẩn hóa, lượt chạy mô hình và",
            "đổi điểm dự đoán về mét. Tuổi quan sát được đo từ lúc đóng dấu thời gian của",
            "khung mô phỏng phát lại đến khi API đọc đồng hồ, trước khi chạy mô hình.",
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
        history, loader = load_test_data(predictor, resolve_data_root())
        scores = evaluate_policy(predictor.model, loader, predictor.normalizer)
        manifest = predictor.manifest
        for threads in thread_counts:
            torch.set_num_threads(threads)
            row = {
                "model_type": manifest["model_type"],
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
                **measure(predictor, history, args.warmup, args.calls),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_reports(rows, args.out)


if __name__ == "__main__":
    main()
