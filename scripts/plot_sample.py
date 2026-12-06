"""Plot one ego-frame sample window (history, neighbours, and future waypoints)."""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from hwil.config import resolve_data_root
from hwil.dataset import load_dataset_config, make_dataloaders

matplotlib.use("Agg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=Path("configs/dataset_v1.yaml"),
        type=Path,
        help="Path to dataset YAML config",
    )
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--index", default=5085, type=int, help="Window index in the split")
    parser.add_argument(
        "--out",
        default=Path("results/figures/sample_window.png"),
        type=Path,
        help="Output PNG path",
    )
    args = parser.parse_args()

    config = load_dataset_config(args.config)
    loaders = make_dataloaders(config, data_root=resolve_data_root(), normalize=False)
    dataset = loaders[args.split].dataset
    sample = dataset[args.index]

    ego_hist = sample["ego_hist"].numpy()  # (K, 6)
    nbr_hist = sample["nbr_hist"].numpy()  # (K, M, 6)
    nbr_mask = sample["nbr_mask"].numpy()  # (K, M)
    target = sample["target"].numpy()  # (N, 2)
    ep_id = int(sample["meta"]["episode_id"])
    t_idx = int(sample["meta"]["t"])
    ts = float(sample["meta"]["timestamp"])

    fig, ax = plt.subplots(figsize=(8.0, 3.4), dpi=120)

    # Plot ego past trajectory (K=5 frames ending at (0, 0)) and future targets (N=10).
    ax.plot(
        ego_hist[:, 0],
        ego_hist[:, 1],
        "-o",
        color="#1f77b4",
        markersize=4.5,
        linewidth=1.8,
        label="Ego history (K=5)",
    )
    ego_to_target = np.vstack([ego_hist[-1:, :2], target])
    ax.plot(
        ego_to_target[:, 0],
        ego_to_target[:, 1],
        "--s",
        color="#2ca02c",
        markersize=4.0,
        linewidth=1.8,
        label="Target waypoints (N=10)",
    )
    ax.scatter([0.0], [0.0], s=85, color="#d62728", zorder=5, label="Current ego (0, 0)")

    # Plot real neighbor vehicles at the current frame t (index K-1) and historical points.
    past_nbr_xy = nbr_hist[:-1][nbr_mask[:-1]][:, :2]
    if len(past_nbr_xy) > 0:
        ax.scatter(
            past_nbr_xy[:, 0],
            past_nbr_xy[:, 1],
            s=16,
            color="#ff7f0e",
            alpha=0.35,
            label="Neighbour history (t-4..t-1)",
        )

    curr_mask = nbr_mask[-1]
    curr_nbr = nbr_hist[-1][curr_mask]
    if len(curr_nbr) > 0:
        ax.scatter(
            curr_nbr[:, 0],
            curr_nbr[:, 1],
            s=52,
            marker="D",
            color="#ff7f0e",
            edgecolors="#333333",
            linewidths=0.6,
            zorder=4,
            label="Neighbours at t",
        )
        # Short heading vectors for current neighbors.
        ax.quiver(
            curr_nbr[:, 0],
            curr_nbr[:, 1],
            curr_nbr[:, 2] * 4.0,
            curr_nbr[:, 3] * 4.0,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.003,
            color="#b85600",
            zorder=4,
        )

    ax.axhline(0.0, color="#888888", linestyle=":", linewidth=0.8)
    ax.axvline(0.0, color="#888888", linestyle=":", linewidth=0.8)
    ax.set_xlim(-45.0, 65.0)
    ax.set_ylim(-10.0, 10.0)
    # Match HighwayEnv top-down screen convention (+y points downward toward right-hand lanes).
    ax.invert_yaxis()
    ax.set_xlabel("x_ego [m] (+x along current ego heading)")
    ax.set_ylabel("y_ego [m] (+y right-hand lanes)")
    ax.set_title(
        f"Sample window in ego frame — {args.split} #{args.index} "
        f"(episode_{ep_id:06d}, t={t_idx}, {ts:.1f}s)"
    )
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9, ncol=2)
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    plt.close(fig)
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
