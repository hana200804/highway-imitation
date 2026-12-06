"""Expert instruction labels and word-level preprocessing for simulated driving."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from random import Random

import numpy as np


class Instruction(StrEnum):
    KEEP_LANE = "KEEP_LANE"
    LANE_LEFT = "LANE_LEFT"
    LANE_RIGHT = "LANE_RIGHT"
    SPEED_UP = "SPEED_UP"
    SLOW_DOWN = "SLOW_DOWN"


LANE_OFFSETS = {Instruction.LANE_LEFT: -1, Instruction.LANE_RIGHT: 1}
_WORD = re.compile(r"[^\W_]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass(frozen=True)
class LabelWindow:
    """Raw expert lane IDs and speeds at t, followed by frames t+1 through t+N."""

    lane_indices: Sequence[int] | np.ndarray
    speeds_mps: Sequence[float] | np.ndarray


@dataclass(frozen=True)
class LabelThresholds:
    speed_up_mps: float = 1.0
    slow_down_mps: float = 1.0

    def __post_init__(self) -> None:
        changes = (self.speed_up_mps, self.slow_down_mps)
        if not all(np.isfinite(value) and value > 0 for value in changes):
            raise ValueError("Speed-change thresholds must be positive and finite")


def label_instruction(
    window: LabelWindow,
    thresholds: LabelThresholds = LabelThresholds(),
) -> Instruction:
    """Label the first lane change, else the net speed change over the horizon.

    The expert future is used only as a training target-side annotation. The
    model never sees future states. The instruction stands in for a navigation
    command given at time t.
    """
    lanes, speeds = window.lane_indices, window.speeds_mps
    if len(lanes) < 2 or len(lanes) != len(speeds):
        raise ValueError("Expected aligned lane and speed sequences with a future frame")

    for lane in lanes[1:]:
        if lane != lanes[0]:
            return Instruction.LANE_LEFT if lane < lanes[0] else Instruction.LANE_RIGHT

    delta_speed = float(speeds[-1]) - float(speeds[0])
    if delta_speed > thresholds.speed_up_mps:
        return Instruction.SPEED_UP
    if delta_speed < -thresholds.slow_down_mps:
        return Instruction.SLOW_DOWN
    return Instruction.KEEP_LANE


def sample_paraphrase(
    instruction: Instruction,
    paraphrases: Mapping[Instruction, Sequence[str]],
    rng: Random,
) -> str:
    """Sample one wording from the caller's train or held-out pool."""
    return rng.choice(paraphrases[instruction])


class WordTokenizer:
    """Fixed-length word IDs fitted from training paraphrases."""

    VERSION = "word-v1"
    PAD = "[PAD]"
    UNK = "[UNK]"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, vocab: dict[str, int], max_length: int) -> None:
        if max_length < 1:
            raise ValueError("Tokenizer max_length must be positive")
        if (
            vocab.get(self.PAD) != self.PAD_ID
            or vocab.get(self.UNK) != self.UNK_ID
            or sorted(vocab.values()) != list(range(len(vocab)))
        ):
            raise ValueError("Expected consecutive vocabulary IDs with PAD=0 and UNK=1")
        self._vocab = dict(vocab)
        self._tokens = [word for word, _ in sorted(vocab.items(), key=lambda pair: pair[1])]
        self.max_length = max_length

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    @classmethod
    def fit(
        cls, train_paraphrases: Mapping[Instruction, Sequence[str]], max_length: int
    ) -> "WordTokenizer":
        words = sorted(
            {
                word
                for phrases in train_paraphrases.values()
                for phrase in phrases
                for word in _words(phrase)
            }
        )
        vocab = {cls.PAD: cls.PAD_ID, cls.UNK: cls.UNK_ID}
        vocab.update({word: index for index, word in enumerate(words, start=2)})
        return cls(vocab, max_length)

    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        words = _words(text)[: self.max_length]
        ids = np.full(self.max_length, self.PAD_ID, dtype=np.int64)
        ids[: len(words)] = [self._vocab.get(word, self.UNK_ID) for word in words]
        return ids, ids != self.PAD_ID

    def decode(self, ids: Sequence[int] | np.ndarray) -> str:
        return " ".join(self._tokens[index] for index in ids if index != self.PAD_ID)

    def save(self, path: str | Path) -> None:
        payload = {
            "version": self.VERSION,
            "max_length": self.max_length,
            "vocab": self._vocab,
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["version"] != cls.VERSION:
            raise ValueError(f"Unsupported tokenizer version: {payload['version']!r}")
        return cls(payload["vocab"], payload["max_length"])
