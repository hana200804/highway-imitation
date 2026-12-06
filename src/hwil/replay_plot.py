"""Draw and encode top-down frames for diagnostics of the highway simulator."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
from matplotlib import patches, transforms
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

WINDOW_BEHIND_M = 25.0
WINDOW_AHEAD_M = 55.0
WINDOW_WIDTH_M = WINDOW_BEHIND_M + WINDOW_AHEAD_M  # 80.0 m
WINDOW_HEIGHT_M = 20.0
DPI = 90
FRAME_WIDTH_PX = 810
FRAME_HEIGHT_PX = 297


@dataclass(frozen=True)
class VehicleBox:
    """World-frame vehicle pose and bounding rectangle dimensions."""

    x: float
    y: float
    heading: float
    speed: float
    length: float
    width: float
    crashed: bool


@dataclass(frozen=True)
class FrameSnapshot:
    """Everything needed to draw one top-down diagnostic frame."""

    step: int
    horizon: int
    time_s: float
    policy_label: str
    density: str
    env_seed: int
    lane_centers_y: tuple[float, ...]
    lane_width_m: float
    ego: VehicleBox
    post_ego: VehicleBox
    post_off_road: bool
    neighbors: tuple[VehicleBox, ...]
    pred_waypoints_world: np.ndarray | None
    expert_waypoints_world: np.ndarray
    safety_accepted: bool | None
    safety_reason: str
    cmd_accel: float
    cmd_steer: float


def _draw_vehicle(
    ax: Axes,
    box: VehicleBox,
    *,
    facecolor: str,
    edgecolor: str,
    linestyle: str = "-",
    alpha: float = 1.0,
    zorder: int = 4,
    draw_nose: bool = True,
) -> None:
    rect = patches.Rectangle(
        (box.x - box.length / 2.0, box.y - box.width / 2.0),
        box.length,
        box.width,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.3,
        linestyle=linestyle,
        alpha=alpha,
        zorder=zorder,
    )
    rot = transforms.Affine2D().rotate_around(box.x, box.y, box.heading) + ax.transData
    rect.set_transform(rot)
    ax.add_patch(rect)
    if draw_nose:
        nx = box.x + 0.34 * box.length * np.cos(box.heading)
        ny = box.y + 0.34 * box.length * np.sin(box.heading)
        ax.plot(
            [box.x, nx],
            [box.y, ny],
            color=edgecolor,
            linewidth=1.3,
            alpha=alpha,
            zorder=zorder + 0.2,
        )


def render_snapshot_rgb(snap: FrameSnapshot) -> np.ndarray:
    """Render one FrameSnapshot to an RGB uint8 array of shape (H, W, 3)."""
    fig = Figure(
        figsize=(FRAME_WIDTH_PX / DPI, FRAME_HEIGHT_PX / DPI), dpi=DPI, facecolor="#ffffff"
    )
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.055, 0.165, 0.925, 0.615])
    ax.set_facecolor("#f8fafc")

    x_min = snap.ego.x - WINDOW_BEHIND_M
    x_max = snap.ego.x + WINDOW_AHEAD_M
    road_mid_y = (
        0.5 * (snap.lane_centers_y[0] + snap.lane_centers_y[-1]) if snap.lane_centers_y else 6.0
    )
    half_h = WINDOW_HEIGHT_M / 2.0
    y_center = float(np.clip(road_mid_y, snap.ego.y - (half_h - 3.0), snap.ego.y + (half_h - 3.0)))
    y_min = y_center - half_h
    y_max = y_center + half_h

    # Road surface and lane markings in world coordinates so dashes scroll with ego motion.
    if snap.lane_centers_y:
        top_edge = snap.lane_centers_y[0] - snap.lane_width_m / 2.0
        bot_edge = snap.lane_centers_y[-1] + snap.lane_width_m / 2.0
        ax.add_patch(
            patches.Rectangle(
                (x_min, top_edge),
                WINDOW_WIDTH_M,
                bot_edge - top_edge,
                facecolor="#e2e8f0",
                edgecolor="none",
                zorder=1,
            )
        )
        ax.plot([x_min, x_max], [top_edge, top_edge], color="#334155", linewidth=1.8, zorder=2)
        ax.plot([x_min, x_max], [bot_edge, bot_edge], color="#334155", linewidth=1.8, zorder=2)

        dash_period = 10.0
        dash_len = 4.5
        k_start = int(np.floor(x_min / dash_period))
        k_stop = int(np.ceil(x_max / dash_period))
        for lane_idx, cy in enumerate(snap.lane_centers_y):
            ax.plot(
                [x_min, x_max],
                [cy, cy],
                color="#cbd5e1",
                linestyle=":",
                linewidth=0.7,
                zorder=1.5,
            )
            ax.text(
                x_min + 1.0,
                cy,
                f"L{lane_idx}",
                fontsize=7.5,
                color="#64748b",
                va="center",
                ha="left",
                zorder=2,
            )
            if lane_idx < len(snap.lane_centers_y) - 1:
                div_y = cy + snap.lane_width_m / 2.0
                for k in range(k_start, k_stop):
                    x0 = max(x_min, k * dash_period)
                    x1 = min(x_max, k * dash_period + dash_len)
                    if x1 > x0:
                        ax.plot([x0, x1], [div_y, div_y], color="#64748b", linewidth=1.2, zorder=2)

    # Neighbor vehicles + speed label on the nearest close neighbor.
    nearest_nbr: VehicleBox | None = None
    nearest_dist = float("inf")
    for nbr in snap.neighbors:
        d = float(np.hypot(nbr.x - snap.ego.x, nbr.y - snap.ego.y))
        if d < nearest_dist:
            nearest_dist = d
            nearest_nbr = nbr
        if nbr.crashed:
            fill, edge = "#fca5a5", "#b91c1c"
        else:
            fill, edge = "#94a3b8", "#334155"
        _draw_vehicle(ax, nbr, facecolor=fill, edgecolor=edge, zorder=4)

    if nearest_nbr is not None and nearest_dist <= 28.0:
        ax.text(
            nearest_nbr.x,
            nearest_nbr.y - nearest_nbr.width * 0.72,
            f"{nearest_nbr.speed:.1f} m/s",
            fontsize=7.5,
            color="#1e293b",
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#ffffff", "alpha": 0.78, "lw": 0.0},
            zorder=8,
        )

    # Ego vehicle (and end-of-step impact outline if crashed during this step).
    if snap.post_ego.crashed:
        ego_fill, ego_edge = "#ef4444", "#7f1d1d"
        _draw_vehicle(
            ax,
            snap.post_ego,
            facecolor="#dc2626",
            edgecolor="#7f1d1d",
            linestyle="--",
            alpha=0.42,
            zorder=4.5,
            draw_nose=False,
        )
    elif snap.safety_accepted is False:
        ego_fill, ego_edge = "#f59e0b", "#78350f"
    else:
        ego_fill, ego_edge = "#2563eb", "#1e3a8a"
    _draw_vehicle(ax, snap.ego, facecolor=ego_fill, edgecolor=ego_edge, zorder=5)

    ego_xy = np.array([[snap.ego.x, snap.ego.y]], dtype=np.float64)
    exp_curve = np.vstack([ego_xy, snap.expert_waypoints_world])
    ax.plot(
        exp_curve[:, 0],
        exp_curve[:, 1],
        "--s",
        color="#15803d",
        markersize=3.6,
        linewidth=1.7,
        zorder=6,
        label="Expert waypoints (IDM/MOBIL)",
    )

    if snap.pred_waypoints_world is not None:
        pred_curve = np.vstack([ego_xy, snap.pred_waypoints_world])
        if snap.safety_accepted:
            ax.plot(
                pred_curve[:, 0],
                pred_curve[:, 1],
                "-o",
                color="#ea580c",
                markersize=3.6,
                linewidth=1.8,
                zorder=7,
                label="Predicted waypoints (policy)",
            )
        else:
            ax.plot(
                pred_curve[:, 0],
                pred_curve[:, 1],
                ":x",
                color="#be123c",
                markersize=5.0,
                linewidth=1.8,
                zorder=7,
                label="Predicted waypoints (rejected)",
            )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_max, y_min)  # HighwayEnv screen convention: +y (right-hand lanes) downward.
    ax.set_xlabel("World x [m]  (ego-centred 80 m × 20 m window)", fontsize=8.0, labelpad=2.0)
    ax.set_ylabel("y [m]", fontsize=8.0, labelpad=2.0)
    ax.tick_params(labelsize=7.5)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9, ncol=2)

    # Header HUD + safety decision badge.
    if snap.safety_reason == "EXPERT":
        safety_str = "N/A (IDM/MOBIL)"
        badge_text, badge_bg, badge_fg = "EXPERT", "#dbeafe", "#1e40af"
    elif snap.safety_reason == "WARMUP":
        safety_str = "WARMUP"
        badge_text, badge_bg, badge_fg = "WARMUP", "#e2e8f0", "#334155"
    elif snap.safety_accepted:
        safety_str = f"ACCEPTED ({snap.safety_reason})"
        badge_text, badge_bg, badge_fg = f"ACCEPTED: {snap.safety_reason}", "#dcfce7", "#166534"
    else:
        safety_str = f"REJECTED ({snap.safety_reason}) -> fallback"
        badge_text, badge_bg, badge_fg = f"REJECTED: {snap.safety_reason}", "#fee2e2", "#991b1b"

    outcome = ""
    if snap.post_ego.crashed:
        outcome = "  |  CRASHED"
        badge_text, badge_bg, badge_fg = "CRASHED!", "#dc2626", "#ffffff"
    elif snap.post_off_road:
        outcome = "  |  OFF-ROAD"
    elif snap.post_ego.speed < 0.1:
        outcome = "  |  STANDSTILL (<0.1 m/s)"

    header_line1 = (
        f"{snap.policy_label}  |  density: {snap.density}  |  env seed: {snap.env_seed}  |  "
        f"step {snap.step:3d}/{snap.horizon}  (t = {snap.time_s:4.1f} s)"
    )
    header_line2 = (
        f"speed: {snap.ego.speed:.2f} → {snap.post_ego.speed:.2f} m/s  |  "
        f"cmd: a = {snap.cmd_accel:+5.2f} m/s², steer = {snap.cmd_steer:+6.3f} rad  |  "
        f"safety: {safety_str}{outcome}"
    )
    fig.text(
        0.055,
        0.925,
        header_line1,
        fontsize=8.8,
        fontweight="bold",
        family="monospace",
        color="#0f172a",
    )
    fig.text(0.055, 0.835, header_line2, fontsize=8.2, family="monospace", color="#334155")
    fig.text(
        0.98,
        0.90,
        badge_text,
        fontsize=8.3,
        fontweight="bold",
        family="monospace",
        color=badge_fg,
        ha="right",
        va="center",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": badge_bg, "edgecolor": badge_fg, "lw": 0.8},
    )

    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def save_gif(frames: list[np.ndarray], out_path: Path, *, fps: float = 5.0) -> None:
    """Write RGB frames to a compact palette-quantized animated GIF."""
    if not frames:
        raise ValueError("Cannot write an empty GIF; check --start-step/--end-step against horizon")
    if not isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    frame_ms = max(20, round(1000.0 / fps))
    quantized = [
        Image.fromarray(frame).quantize(
            colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        for frame in frames
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        out_path,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=frame_ms,
        loop=0,
        optimize=False,
    )
