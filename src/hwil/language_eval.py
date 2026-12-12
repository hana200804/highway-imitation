"""Issue an instruction in HighwayEnv and score its response in simulation time."""

from collections.abc import Callable, Mapping, Sequence
from random import Random

from highway_env.envs.common.abstract import AbstractEnv
from torch import Tensor

from hwil.config import Config
from hwil.language import (
    ABLATIONS,
    LANE_OFFSETS,
    Decision,
    EgoState,
    Instruction,
    InstructionValidator,
    NeighborState,
    Reason,
    Scene,
    ValidatorConfig,
    WordTokenizer,
    sample_paraphrase,
)
from hwil.language_dataset import encode_text


class BenchmarkInstructionValidator(InstructionValidator):
    """Use the known evaluation label for scene eligibility and outcome scoring."""

    def __init__(
        self,
        tokenizer: WordTokenizer,
        config: ValidatorConfig,
        paraphrases: Mapping[Instruction | str, Sequence[str]],
    ) -> None:
        super().__init__(tokenizer, config)
        self.labels = {
            text: Instruction(label) for label, phrases in paraphrases.items() for text in phrases
        }
        if len(self.labels) != sum(map(len, paraphrases.values())):
            raise ValueError("Benchmark paraphrases must be unique")

    def assess(self, instruction_text: str, ego_state: EgoState, scene: Scene) -> Decision:
        label = self.labels.get(instruction_text)
        if label is None:
            return Decision(False, Reason.LOW_CONFIDENCE, None, 0.0)
        return self.assess_label(label, ego_state, scene)


def instruction_scene(env: AbstractEnv) -> tuple[EgoState, Scene]:
    """Read the straight-road lane graph and both front and rear traffic."""
    ego = env.vehicle
    road_start, road_end, lane = ego.lane_index
    longitudinal, _ = ego.lane.local_coordinates(ego.position)
    neighbors = tuple(
        NeighborState(
            other.lane_index[2],
            float(ego.lane.local_coordinates(other.position)[0] - longitudinal),
        )
        for other in env.road.vehicles
        if other is not ego and other.lane_index[:2] == (road_start, road_end)
    )
    return EgoState(lane, float(ego.speed)), Scene(
        len(env.road.network.graph[road_start][road_end]),
        float(ego.lane.speed_limit),
        neighbors,
    )


def select_feasible_request(
    env: AbstractEnv,
    preferred: int,
    pools: Mapping[Instruction, Sequence[str]],
    validator: InstructionValidator,
    seed: int,
) -> str:
    """Pick the first scene-feasible instruction starting from ``preferred`` in class order."""
    labels = tuple(Instruction)
    ego, scene = instruction_scene(env)
    rng = Random(seed)
    for label in labels[preferred:] + labels[:preferred]:
        text = sample_paraphrase(label, pools, rng)
        decision = validator.assess(text, ego, scene)
        if decision.accepted or decision.reason == Reason.INVALID_SCENE:
            return text
    raise ValueError("The held-out pool must have an accepted KEEP_LANE phrase")


class InstructionRollout:
    """Submit one command on the first inference step and track its outcome."""

    def __init__(
        self,
        source: Callable[[AbstractEnv], str],
        validator: InstructionValidator,
        paraphrases: Mapping[Instruction, Sequence[str]],
        *,
        mode: str,
        seed: int,
        response_steps: int,
        speed_delta_mps: float,
        text_features: dict[str, Tensor] | None = None,
    ) -> None:
        if mode not in ABLATIONS or response_steps < 1 or speed_delta_mps <= 0:
            raise ValueError("Invalid instruction rollout settings")
        self.source = source
        self.validator = validator
        self.paraphrases = paraphrases
        self.mode = mode
        self.rng = Random(seed)
        self.response_steps = response_steps
        self.speed_delta_mps = speed_delta_mps
        self.text_features = text_features
        self.fallback_text = paraphrases[Instruction.KEEP_LANE][0]
        self.fallback = self._encode(self.fallback_text)
        self.request: str | None = None
        self.issue_step: int | None = None
        self.decision: Decision | None = None
        self.initial: EgoState | None = None
        self.input_text = self.fallback_text
        self.input_instruction: Instruction | None = Instruction.KEEP_LANE
        self.input = self.fallback
        self.elapsed = 0
        self.first_lane: int | None = None
        self.followed = False

    def _encode(self, text: str) -> dict[str, Tensor]:
        inputs = encode_text(text, self.validator.tokenizer, self.text_features)
        return {key: value.unsqueeze(0) for key, value in inputs.items()}

    def _submit(self, env: AbstractEnv, step: int) -> None:
        self.request = self.source(env)
        self.issue_step = step
        self.initial, scene = instruction_scene(env)
        self.decision = self.validator.check(self.request, self.initial, scene)
        if self.mode == "no_language":
            self.input_instruction, self.input_text = None, None
        elif self.decision.accepted:
            self.input_instruction = self.decision.parsed_instruction
            self.input_text = self.request
            if self.mode == "random":
                candidates = [
                    (label, sample_paraphrase(label, self.paraphrases, self.rng))
                    for label in Instruction
                    if label != self.input_instruction
                ]
                feasible = [
                    (label, text)
                    for label, text in candidates
                    if self.validator.assess(text, self.initial, scene).accepted
                ]
                if feasible:
                    self.input_instruction, self.input_text = self.rng.choice(feasible)
                else:
                    self.input_instruction, self.input_text = None, ""
            elif self.mode == "empty":
                self.input_instruction, self.input_text = None, ""
            self.input = self._encode(self.input_text)

    def before_predict(self, env: AbstractEnv, step: int, batch: dict[str, Tensor]) -> None:
        if self.decision is None:
            self._submit(env, step)
        if self.mode != "no_language":
            batch.update(self.input if self.elapsed < self.response_steps else self.fallback)

    def _speed_met(self, label: Instruction | None, speed: float) -> bool:
        delta = speed - self.initial.speed_mps
        if label == Instruction.SPEED_UP:
            return delta >= self.speed_delta_mps
        if label == Instruction.SLOW_DOWN:
            return delta <= -self.speed_delta_mps
        return False

    def after_step(self, env: AbstractEnv) -> None:
        if (
            self.decision is None
            or not self.decision.accepted
            or self.elapsed >= self.response_steps
        ):
            return
        self.elapsed += 1
        ego = env.vehicle
        lane = ego.lane_index[2]
        safe = not ego.crashed and ego.on_road
        if safe and lane != self.initial.lane_index and self.first_lane is None:
            self.first_lane = lane
        label = self.decision.parsed_instruction
        if label == Instruction.KEEP_LANE:
            self.followed = self.elapsed == self.response_steps and self.first_lane is None and safe
        elif label in LANE_OFFSETS:
            self.followed = self.first_lane == self.initial.lane_index + LANE_OFFSETS[label]
        elif safe:
            self.followed |= self._speed_met(label, ego.speed)

    def metrics(self) -> Config:
        accepted = self.decision is not None and self.decision.accepted
        return {
            "instruction_text": self.request,
            "instruction_step": self.issue_step,
            "instruction_accepted": accepted,
            "instruction_reason": self.decision.reason if self.decision is not None else None,
            "requested_instruction": (
                self.decision.parsed_instruction if self.decision is not None else None
            ),
            "input_instruction": self.input_instruction if self.decision is not None else None,
            "input_text": self.input_text if self.decision is not None else None,
            "followed": self.followed if accepted else None,
        }
