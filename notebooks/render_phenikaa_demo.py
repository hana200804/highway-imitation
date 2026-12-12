"""Render the English-captioned Phenikaa-X demo from the original EXP-24 checkpoint."""

from __future__ import annotations

import argparse
import csv
import subprocess
from datetime import timedelta
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import torch
from PIL import Image, ImageDraw, ImageFont

from hwil.config import load_inherited_config
from hwil.dataset import Normalizer
from hwil.eval import load_eval_config
from hwil.train import load_checkpoint
from notebooks.demo_phase10 import (
    DEFAULT_EVAL_CONFIG,
    EpisodeRun,
    render_side_by_side_frame,
    run_paired_comparison,
    validate_phase10_checkpoint,
)
from scripts.phase10_release import EXP24_SHA256, file_sha256

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1600, 900
BG, PANEL, LINE = "#101a26", "#162637", "#2e4358"
INK, MUTED, ACCENT, ALERT = "#f2f6fb", "#b5c6d8", "#79efd3", "#ffb596"
CUES = (
    (0, "Can a simulated driving policy follow an English command? We tested it in highway-env."),
    (7, "The policy receives five grayscale frames, the car's speed and a normalized command."),
    (12, "A safety check screens the predicted waypoints before steering and speed control."),
    (17, "We replay the same scene twice: with a left-lane request and with empty input."),
    (
        23,
        "Orange dots mark accepted waypoints. Red crosses mark rejected predictions.",
    ),
    (
        29,
        "The instructed car reaches lane zero. The other stays in lane one. Neither crashes here.",
    ),
    (38, "Here, both cars brake when the safety check rejects their early predictions."),
    (45, "Even with the correct command, the car fails to gain the required one meter per second."),
    (
        52,
        "On eighty matched maneuver scenarios, correct input completed thirty-two. "
        "Empty input completed twenty-one.",
    ),
    (
        60,
        "A different random command completed nineteen. "
        "The pixel and speed baseline completed fourteen.",
    ),
    (
        67,
        "Right-lane changes varied by training seed. "
        "Speed-up failed in all seventy-five tested episodes across three seeds.",
    ),
    (
        74,
        "Fixed rules handle supported phrases. "
        "The policy was trained and tested in simulation with scripted expert data.",
    ),
)
DURATION = 81


@cache
def font(size: int, style: str = "regular") -> ImageFont.FreeTypeFont:
    family = {"regular": "DejaVuSans", "bold": "DejaVuSans-Bold", "mono": "DejaVuSansMono"}
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / f"{family[style]}.ttf"
    return ImageFont.truetype(str(path), size)


def text(draw, position, label, size, *, color=INK, style="regular", anchor="lt"):
    draw.text(position, label, font=font(size, style), fill=color, anchor=anchor)


def card(draw, box, *, fill=PANEL, outline=LINE, radius=18):
    draw.rounded_rectangle(box, radius, fill=fill, outline=outline, width=2)


def canvas(section: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    text(draw, (72, 44), "HIGHWAY IMITATION   /   EXP-24", 21, color=ACCENT, style="mono")
    text(draw, (1528, 44), section, 21, color=MUTED, style="mono", anchor="rt")
    draw.line((72, 82, 1528, 82), fill=LINE, width=2)
    return image, draw


def title(draw, heading: str, subheading: str) -> None:
    text(draw, (72, 113), heading, 58, style="bold")
    text(draw, (73, 193), subheading, 24, color=MUTED)


def caption(draw, index: int) -> None:
    _, sentence = CUES[index]
    lines = [""]
    for word in sentence.split():
        line = f"{lines[-1]} {word}".strip()
        if font(28).getlength(line) > 1300:
            lines.append(word)
        else:
            lines[-1] = line
    card(draw, (72, 766, 1528, 862), fill="#0a121b")
    for line_index, line in enumerate(lines):
        y = 815 + (line_index - (len(lines) - 1) / 2) * 34
        text(draw, (800, y), line, 28, anchor="mm")


def opening(road: Image.Image) -> Image.Image:
    image, draw = canvas("PHENIKAA-X PORTFOLIO DEMO")
    text(draw, (72, 136), "Learning to drive", 90, style="bold")
    text(draw, (72, 242), "by instruction", 90, color=ACCENT, style="bold")
    text(draw, (76, 369), "A language-conditioned imitation policy in highway-env", 30)
    card(draw, (72, 431, 1528, 718))
    previews = [(104, "CORRECT INSTRUCTION"), (817, "EMPTY INSTRUCTION")]
    for index, (x, label) in enumerate(previews):
        text(draw, (x, 457), label, 20, color=(ACCENT, MUTED)[index], style="mono")
        image.paste(road_panel(road, index, 679), (x, 495))
    text(
        draw,
        (800, 685),
        "Paired simulation preview · scenario 100001",
        20,
        color=MUTED,
        anchor="mm",
    )
    caption(draw, 0)
    return image


def pipeline(index: int) -> Image.Image:
    image, draw = canvas("POLICY")
    title(draw, "From command to control", "Behavior cloning from IDM/MOBIL expert trajectories")
    stages = (
        ("Policy input", ("5 grayscale frames", "160 × 64 + ego speed", "Rule-based text parser")),
        ("Pixel CNN", ("Image and speed", "features conditioned", "on the command")),
        ("Waypoints", ("10 predicted points", "in the ego frame", "SafetyLayer check")),
        ("Control", ("Pure pursuit steering", "PID speed control", "Brake on rejection")),
    )
    for stage, (label, lines) in enumerate(stages):
        x = 72 + stage * 368
        highlighted = stage // 2 == index - 1
        card(draw, (x, 277, x + 352, 591), outline=ACCENT if highlighted else LINE)
        text(draw, (x + 25, 317), label, 34, style="bold")
        for line_index, line in enumerate(lines):
            text(draw, (x + 25, 399 + line_index * 43), line, 24, color=MUTED)
        if stage < len(stages) - 1:
            text(draw, (x + 359, 430), "→", 28, color=ACCENT, anchor="mm")
    text(
        draw,
        (72, 642),
        "Example: “Move one lane to the left” → “change to the left lane”",
        26,
        color=ACCENT,
    )
    caption(draw, index)
    return image


def road_panel(road: Image.Image, side: int, width: int) -> Image.Image:
    # Crop to the road axes of each authentic debug view, retaining lane and vehicle markers.
    offset = side * (road.width // 2 + 2)
    cropped = road.crop((offset + 46, 66, offset + 794, 249))
    return cropped.resize(
        (width, round(width * cropped.height / cropped.width)), Image.Resampling.LANCZOS
    )


def replay(
    road: Image.Image,
    pair: tuple[EpisodeRun, EpisodeRun],
    frame_index: int,
    cue_index: int,
    *,
    hold: bool,
) -> Image.Image:
    correct = pair[0]
    step = correct.steps[frame_index]
    image, draw = canvas(f"PAIRED REPLAY   /   SCENARIO {correct.env_seed}")
    speed_label = "0.5× replay" if correct.env_seed == 100001 else "1× replay"
    title(
        draw, f"“{correct.requested_text}”", f"Same checkpoint and starting traffic · {speed_label}"
    )
    for side, (run, label, color) in enumerate(
        zip(pair, ("CORRECT INSTRUCTION", "EMPTY INSTRUCTION"), (ACCENT, MUTED), strict=True)
    ):
        current = run.steps[min(frame_index, len(run.steps) - 1)]
        x = 72 + side * 739
        card(draw, (x, 254, x + 717, 660))
        text(draw, (x + 24, 279), label, 22, color=color, style="mono")
        image.paste(road_panel(road, side, 667), (x + 25, 326))
        text(
            draw,
            (x + 25, 513),
            f"Lane {current.post_ego.lane}   ·   {current.post_ego.speed:.1f} m/s",
            31,
            style="bold",
        )
        status = (
            "Warm-up"
            if current.waypoints is None
            else "Fallback · infeasible acceleration"
            if current.safety_fallback
            else "Waypoints accepted"
        )
        text(draw, (x + 25, 566), status, 22, color=ALERT if current.safety_fallback else MUTED)
        if hold:
            followed = "Completed" if run.metrics["followed"] else "Incomplete"
            fallbacks = sum(item.safety_fallback for item in run.steps)
            checks = sum(item.waypoints is not None for item in run.steps)
            text(
                draw,
                (x + 25, 612),
                f"{followed}   ·   {fallbacks}/{checks} safety fallbacks",
                22,
                color=color,
                style="bold",
            )
    text(
        draw,
        (72, 684),
        f"SIM {step.time_s:>4.1f} / 6.0 s  ·  POST-STEP TELEMETRY",
        20,
        style="mono",
        color=MUTED,
    )
    text(
        draw,
        (1528, 684),
        "Orange dots  ·  Accepted     Red crosses  ·  Rejected",
        20,
        color=MUTED,
        anchor="rt",
    )
    draw.rectangle((72, 722, 1528, 728), fill=LINE)
    draw.rectangle((72, 722, 72 + round(1456 * step.time_s / 6), 728), fill=ACCENT)
    caption(draw, cue_index)
    return image


def benchmark(index: int) -> Image.Image:
    image, draw = canvas("CLOSED-LOOP BENCHMARK")
    title(
        draw,
        "Does the command help?",
        "Completed maneuvers · 80 matched scenarios · training seed 0",
    )
    with (ROOT / "results/language_pixels_v2.csv").open(newline="", encoding="utf-8") as stream:
        by_mode = {
            row["mode"]: row
            for row in csv.DictReader(stream)
            if row["scope"] == "closed_loop" and row["label"] == "maneuvers"
        }
    series = (
        ("correct", "Correct command"),
        ("empty", "Empty command"),
        ("random", "Different random command"),
        ("no_language", "Pixels + speed baseline"),
    )
    for series_index, (mode, label) in enumerate(series):
        count = int(by_mode[mode]["followed"])
        total = int(by_mode[mode]["accepted"])
        y = 280 + series_index * 90
        color = ACCENT if mode == "correct" else "#8aa9c8"
        text(draw, (74, y + 26), label, 26, anchor="lm")
        card(draw, (509, y, 1317, y + 50), radius=8)
        draw.rounded_rectangle(
            (510, y + 1, 510 + round(806 * count / total), y + 49), 8, fill=color
        )
        text(draw, (1525, y + 26), f"{count} / {total}", 33, color=color, style="mono", anchor="rm")
    text(draw, (74, 674), "Normal traffic · one trained checkpoint per model", 23, color=MUTED)
    text(
        draw,
        (1528, 674),
        "Source: results/language_pixels_v2",
        22,
        color=MUTED,
        style="mono",
        anchor="rt",
    )
    caption(draw, index)
    return image


def limitations(index: int) -> Image.Image:
    image, draw = canvas("LIMITS")
    title(draw, "Where the policy struggles", "EXP-24 maneuver diagnostics · correct instruction")
    for x, heading, number, lines in (
        (
            72,
            "Right-lane changes",
            "0 / 20   →   18 / 20",
            ("Seed 0 to seed 2", "Seed 1 completed 9 / 20"),
        ),
        (
            811,
            "Speed-up attempts",
            "0 / 75",
            ("Across three training seeds", "25 scenarios per seed"),
        ),
    ):
        card(draw, (x, 266, x + 717, 558))
        text(draw, (x + 27, 303), heading, 29, color=MUTED)
        text(draw, (x + 25, 367), number, 48, color=ALERT, style="bold")
        for line_index, line in enumerate(lines):
            text(draw, (x + 27, 456 + line_index * 38), line, 23)
    text(
        draw,
        (72, 621),
        "Simulation only  ·  Synthetic grayscale  ·  Scripted expert  ·  Rule-based English",
        24,
        color=ACCENT,
    )
    text(
        draw,
        (72, 677),
        "highway-imitation  /  notebook, replay traces and benchmark report",
        22,
        color=MUTED,
        style="mono",
    )
    caption(draw, index)
    return image


def cue_at(second: float) -> int:
    return max(index for index, (start, _) in enumerate(CUES) if start <= second)


def render_frames(pairs):
    left, speed = pairs
    first_road = Image.fromarray(render_side_by_side_frame(*left, 18))
    yield opening(first_road), 7
    yield pipeline(1), 5
    yield pipeline(2), 5
    for pair, start, interval, hold_cues in (
        (left, 17, 0.4, ((5, 9),)),
        (speed, 38, 0.2, ((6, 1), (7, 7))),
    ):
        total = len(pair[0].steps)
        for index in range(total):
            road = Image.fromarray(render_side_by_side_frame(*pair, index))
            yield replay(road, pair, index, cue_at(start + index * interval), hold=False), interval
        for cue_index, seconds in hold_cues:
            yield replay(road, pair, total - 1, cue_index, hold=True), seconds
    yield benchmark(8), 8
    yield benchmark(9), 7
    yield limitations(10), 7
    yield limitations(11), 7


def srt_time(seconds: int) -> str:
    return f"{timedelta(seconds=seconds)!s:0>8},000"


def write_captions(path: Path) -> None:
    ends = [start for start, _ in CUES[1:]] + [DURATION]
    entries = [
        f"{number}\n{srt_time(start)} --> {srt_time(end)}\n{line}\n"
        for number, ((start, line), end) in enumerate(zip(CUES, ends, strict=True), start=1)
    ]
    path.write_text("\n".join(entries), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if file_sha256(args.checkpoint) != EXP24_SHA256:
        parser.error("The portfolio replay requires the original EXP-24 seed 0 checkpoint.")

    torch.set_num_threads(1)
    config = load_inherited_config(DEFAULT_EVAL_CONFIG)
    config.update(load_eval_config(DEFAULT_EVAL_CONFIG.parent / config["eval_config"]))
    model, checkpoint = load_checkpoint(args.checkpoint)
    validate_phase10_checkpoint(checkpoint, eval_config=config)
    normalizer = Normalizer.from_dict(checkpoint["normalization_stats"])
    pairs = [
        run_paired_comparison(config, checkpoint, model, normalizer, env_seed=seed)
        for seed in (100001, 100003)
    ]
    if any(len(run.steps) != 30 for pair in pairs for run in pair):
        raise ValueError("The edit requires two full 30-step paired replays.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as work:
        records = ["ffconcat version 1.0"]
        durations = []
        for index, (frame, duration) in enumerate(render_frames(pairs)):
            name = f"frame-{index:03}.png"
            frame.save(Path(work) / name)
            records.extend([f"file '{name}'", f"duration {duration}"])
            durations.append(duration)
        if abs(sum(durations) - DURATION) > 0.001:
            raise ValueError("Visual and caption timing disagree.")
        records.append(f"file '{name}'")
        manifest = Path(work) / "edit.ffconcat"
        manifest.write_text("\n".join(records) + "\n", encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-i",
                str(manifest),
                "-t",
                str(DURATION),
                "-vf",
                "fps=25",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(args.out),
            ],
            check=True,
        )
    write_captions(args.out.with_suffix(".en.srt"))


if __name__ == "__main__":
    main()
