"""Expert instruction labels and word-level preprocessing for simulated driving."""

import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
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
ABLATIONS = ("correct", "random", "empty", "no_language")
_WORD = re.compile(r"[^\W_]+")
_LOGGER = logging.getLogger(__name__)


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
    CANONICAL_VERSION = "word-canonical-v1"
    PAD = "[PAD]"
    UNK = "[UNK]"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(
        self,
        vocab: dict[str, int],
        max_length: int,
        *,
        canonical_phrases: dict[str, str] | None = None,
    ) -> None:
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
        self._canonical_phrases = dict(canonical_phrases or {})
        if canonical_phrases is not None and self._canonical_phrases.keys() != set(Instruction):
            raise ValueError("Canonical phrases must cover every instruction")
        for label, phrase in self._canonical_phrases.items():
            words = _words(phrase)
            if (
                _parse_instruction(words) != label
                or len(words) > self.max_length
                or any(word not in self._vocab for word in words)
            ):
                raise ValueError(f"Invalid canonical phrase for {label}: {phrase!r}")

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    def is_known(self, word: str) -> bool:
        return word in self._vocab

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

    def with_canonical_commands(
        self, train_paraphrases: Mapping[Instruction, Sequence[str]]
    ) -> "WordTokenizer":
        """Encode supported paraphrases with one representative from the train pool."""
        return WordTokenizer(
            self._vocab,
            self.max_length,
            canonical_phrases={label.value: train_paraphrases[label][0] for label in Instruction},
        )

    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        words = _words(text)
        if self._canonical_phrases:
            phrase = self._canonical_phrases.get(_parse_instruction(words))
            if phrase is not None:
                words = _words(phrase)
        words = words[: self.max_length]
        ids = np.full(self.max_length, self.PAD_ID, dtype=np.int64)
        ids[: len(words)] = [self._vocab.get(word, self.UNK_ID) for word in words]
        return ids, ids != self.PAD_ID

    def decode(self, ids: Sequence[int] | np.ndarray) -> str:
        return " ".join(self._tokens[index] for index in ids if index != self.PAD_ID)

    def to_dict(self) -> dict:
        payload = {
            "version": self.VERSION,
            "max_length": self.max_length,
            "vocab": dict(self._vocab),
        }
        if self._canonical_phrases:
            payload.update(
                version=self.CANONICAL_VERSION, canonical_phrases=self._canonical_phrases.copy()
            )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping) -> "WordTokenizer":
        if payload["version"] == cls.CANONICAL_VERSION:
            return cls(
                payload["vocab"],
                payload["max_length"],
                canonical_phrases=payload["canonical_phrases"],
            )
        if payload["version"] != cls.VERSION:
            raise ValueError(f"Unsupported tokenizer version: {payload['version']!r}")
        return cls(payload["vocab"], payload["max_length"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class Reason(StrEnum):
    OK = "OK"
    EMPTY = "EMPTY"
    OUT_OF_VOCAB = "OUT_OF_VOCAB"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    INVALID_SCENE = "INVALID_SCENE"
    NO_SUCH_LANE = "NO_SUCH_LANE"
    TARGET_LANE_OCCUPIED = "TARGET_LANE_OCCUPIED"
    AT_SPEED_LIMIT = "AT_SPEED_LIMIT"
    BELOW_MIN_SPEED = "BELOW_MIN_SPEED"


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: Reason
    parsed_instruction: Instruction | None
    confidence: float


@dataclass(frozen=True)
class EgoState:
    lane_index: int
    speed_mps: float


@dataclass(frozen=True)
class NeighborState:
    lane_index: int
    longitudinal_offset_m: float  # Relative to ego along the road, positive ahead.


@dataclass(frozen=True)
class Scene:
    lane_count: int
    speed_limit_mps: float
    neighbors: Sequence[NeighborState] = ()


@dataclass(frozen=True)
class ValidatorConfig:
    max_unk_fraction: float = 0.25
    target_lane_gap_m: float = 10.0
    min_speed_mps: float = 5.0
    min_speed_margin_mps: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.max_unk_fraction < 1:
            raise ValueError("max_unk_fraction must be in [0, 1)")
        limits = (self.target_lane_gap_m, self.min_speed_mps, self.min_speed_margin_mps)
        if not all(np.isfinite(value) and value >= 0 for value in limits):
            raise ValueError("Lane gap, minimum speed, and speed margin must be non-negative")


_LANE_COMMAND = (
    r"(?:change|move|shift|switch) (?:one lane (?:to the )?{direction}|"
    r"(?:to |into )?(?:the )?{direction}(?: lane)?)"
)
_INSTRUCTION_PATTERNS = {
    Instruction.KEEP_LANE: re.compile(
        r"(?:keep|stay in|remain in|hold) (?:(?:your|the|this) )?(?:current )?lane"
    ),
    Instruction.LANE_LEFT: re.compile(_LANE_COMMAND.format(direction="left")),
    Instruction.LANE_RIGHT: re.compile(_LANE_COMMAND.format(direction="right")),
    Instruction.SPEED_UP: re.compile(
        r"speed up|accelerate|(?:increase|raise) (?:your |the )?speed"
    ),
    Instruction.SLOW_DOWN: re.compile(
        r"slow down|decelerate|(?:reduce|lower) (?:your |the )?speed"
    ),
}


def _parse_instruction(words: Sequence[str]) -> Instruction | None:
    command = " ".join(words)
    matches = [label for label, rule in _INSTRUCTION_PATTERNS.items() if rule.fullmatch(command)]
    return matches[0] if len(matches) == 1 else None


class InstructionValidator:
    """Parse one complete command and check it against the current road scene."""

    def __init__(
        self, tokenizer: WordTokenizer, config: ValidatorConfig = ValidatorConfig()
    ) -> None:
        self.tokenizer = tokenizer
        self.config = config
        self.rejection_counts: Counter[Reason] = Counter()

    def check(self, instruction_text: str, ego_state: EgoState, scene: Scene) -> Decision:
        decision = self.assess(instruction_text, ego_state, scene)
        if not decision.accepted:
            self.rejection_counts[decision.reason] += 1
            _LOGGER.warning("Instruction rejected: %s", decision.reason)
        return decision

    def assess(self, instruction_text: str, ego_state: EgoState, scene: Scene) -> Decision:
        """Check a candidate without recording a submitted instruction."""
        words = _words(instruction_text)
        if not words:
            return Decision(False, Reason.EMPTY, None, 0.0)
        unk_fraction = sum(not self.tokenizer.is_known(word) for word in words) / len(words)
        if unk_fraction > self.config.max_unk_fraction:
            return Decision(False, Reason.OUT_OF_VOCAB, None, 0.0)

        instruction = _parse_instruction(words)
        if instruction is None:
            return Decision(False, Reason.LOW_CONFIDENCE, None, 0.0)
        return self.assess_label(instruction, ego_state, scene, confidence=1.0 - unk_fraction)

    def assess_label(
        self,
        instruction: Instruction,
        ego_state: EgoState,
        scene: Scene,
        *,
        confidence: float = 1.0,
    ) -> Decision:
        """Validate a known benchmark label against the scene without parsing text."""
        if (
            not isfinite(ego_state.speed_mps)
            or not isfinite(scene.speed_limit_mps)
            or not 0 <= ego_state.lane_index < scene.lane_count
            or not isfinite(scene.lane_count)
            or any(
                not 0 <= neighbor.lane_index < scene.lane_count
                or not isfinite(neighbor.longitudinal_offset_m)
                for neighbor in scene.neighbors
            )
        ):
            return Decision(False, Reason.INVALID_SCENE, instruction, confidence)

        if instruction in LANE_OFFSETS:
            target_lane = ego_state.lane_index + LANE_OFFSETS[instruction]
            if not 0 <= target_lane < scene.lane_count:
                return Decision(False, Reason.NO_SUCH_LANE, instruction, confidence)
            if any(
                neighbor.lane_index == target_lane
                and abs(neighbor.longitudinal_offset_m) <= self.config.target_lane_gap_m
                for neighbor in scene.neighbors
            ):
                return Decision(False, Reason.TARGET_LANE_OCCUPIED, instruction, confidence)
        if instruction == Instruction.SPEED_UP and ego_state.speed_mps >= scene.speed_limit_mps:
            return Decision(False, Reason.AT_SPEED_LIMIT, instruction, confidence)
        min_with_margin = self.config.min_speed_mps + self.config.min_speed_margin_mps
        if instruction == Instruction.SLOW_DOWN and ego_state.speed_mps <= min_with_margin:
            return Decision(False, Reason.BELOW_MIN_SPEED, instruction, confidence)
        return Decision(True, Reason.OK, instruction, confidence)
