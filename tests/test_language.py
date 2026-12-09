from pathlib import Path
from random import Random

import gymnasium as gym
import numpy as np
import pytest
from highway_env.envs.highway_env import HighwayEnv

from hwil.config import load_config
from hwil.language import (
    LANE_OFFSETS,
    Decision,
    EgoState,
    Instruction,
    InstructionValidator,
    LabelThresholds,
    LabelWindow,
    NeighborState,
    Reason,
    Scene,
    ValidatorConfig,
    WordTokenizer,
    label_instruction,
    sample_paraphrase,
)

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs/language.yaml")


@pytest.mark.parametrize(
    ("future_lanes", "final_speed", "expected"),
    [
        ([1] * 10, 21.0, Instruction.KEEP_LANE),
        ([1] * 10, 18.5, Instruction.SLOW_DOWN),
        ([1] * 10, 21.5, Instruction.SPEED_UP),
        ([1] * 9 + [0], 22.0, Instruction.LANE_LEFT),
        ([1] * 9 + [2], 18.0, Instruction.LANE_RIGHT),
        ([2] + [1] * 9, 20.0, Instruction.LANE_RIGHT),
        ([0, 2] + [1] * 8, 20.0, Instruction.LANE_LEFT),
    ],
)
def test_label_instruction(future_lanes, final_speed, expected):
    window = LabelWindow([1, *future_lanes], [20.0] * 10 + [final_speed])
    assert label_instruction(window) == expected


def test_speed_thresholds_are_configurable_and_use_net_change():
    thresholds = LabelThresholds(speed_up_mps=2.0, slow_down_mps=3.0)
    assert label_instruction(LabelWindow([1, 1, 1], [20, 25, 22]), thresholds) == (
        Instruction.KEEP_LANE
    )
    assert label_instruction(LabelWindow([1, 1], [20, 17]), thresholds) == Instruction.KEEP_LANE
    assert label_instruction(LabelWindow([1, 1], [20, 16]), thresholds) == Instruction.SLOW_DOWN


def test_invalid_label_window():
    with pytest.raises(ValueError, match="aligned"):
        label_instruction(LabelWindow([1, 1], [20]))


@pytest.mark.smoke
def test_lane_offsets_match_highway_env_meta_actions():
    with gym.make(
        "highway-v0",
        config={"lanes_count": 3, "initial_lane_id": 1, "vehicles_count": 0},
    ) as env:
        assert isinstance(env.unwrapped, HighwayEnv)
        for instruction, offset in LANE_OFFSETS.items():
            env.reset(seed=42)
            ego = env.unwrapped.vehicle
            initial = ego.target_lane_index[2]
            action = env.unwrapped.action_type.actions_indexes[instruction.value]
            env.step(action)
            target = ego.target_lane_index[2]
            assert initial == 1
            assert target == initial + offset
            assert label_instruction(LabelWindow([initial, target], [20.0, 20.0])) == instruction


def test_paraphrase_pools_are_disjoint_and_seeded():
    train = CONFIG["paraphrases"]["train"]
    held_out = CONFIG["paraphrases"]["held_out"]
    assert set(train) == set(held_out) == set(Instruction)
    for instruction in Instruction:
        assert len(set(train[instruction])) >= 4
        assert len(held_out[instruction]) >= 1
        assert set(train[instruction]).isdisjoint(held_out[instruction])
    first, second = Random(42), Random(42)
    assert [sample_paraphrase(item, train, first) for item in Instruction] == [
        sample_paraphrase(item, train, second) for item in Instruction
    ]


def test_tokenizer_round_trip_padding_and_unknowns(tmp_path):
    tokenizer = WordTokenizer.fit({Instruction.SPEED_UP: ["Speed up"]}, max_length=4)
    ids, mask = tokenizer.encode("SPEED-up, please!")
    np.testing.assert_array_equal(ids, [2, 3, 1, 0])
    np.testing.assert_array_equal(mask, [True, True, True, False])
    assert ids.dtype == np.int64
    assert mask.dtype == np.bool_
    assert tokenizer.decode(ids) == "speed up [UNK]"

    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    reloaded = WordTokenizer.load(path)
    np.testing.assert_array_equal(reloaded.encode("SPEED-up, please!")[0], ids)
    np.testing.assert_array_equal(reloaded.encode("SPEED-up, please!")[1], mask)
    assert reloaded.decode(ids) == tokenizer.decode(ids)
    assert reloaded.vocab_size == 4


def test_tokenizer_truncation_and_empty_text():
    tokenizer = WordTokenizer.fit({Instruction.KEEP_LANE: ["Keep your lane"]}, max_length=2)
    ids, mask = tokenizer.encode("Keep your lane")
    assert tokenizer.decode(ids) == "keep your"
    assert mask.all()
    ids, mask = tokenizer.encode(" ! ")
    assert not ids.any()
    assert not mask.any()


def test_canonical_tokenizer_encodes_phrasing_by_command_and_round_trips():
    pools = CONFIG["paraphrases"]
    raw = WordTokenizer.fit(pools["train"], **CONFIG["tokenizer"])
    tokenizer = WordTokenizer.from_dict(raw.with_canonical_commands(pools["train"]).to_dict())
    encoded_commands = set()
    for label in Instruction:
        expected_ids, expected_mask = raw.encode(pools["train"][label][0])
        encoded_commands.add(tuple(expected_ids))
        for text in [*pools["train"][label], *pools["held_out"][label]]:
            ids, mask = tokenizer.encode(text)
            np.testing.assert_array_equal(ids, expected_ids)
            np.testing.assert_array_equal(mask, expected_mask)
    assert len(encoded_commands) == len(Instruction)
    assert not tokenizer.encode("")[1].any()
    assert tokenizer.to_dict()["version"] == WordTokenizer.CANONICAL_VERSION
    assert raw.to_dict()["version"] == WordTokenizer.VERSION


@pytest.fixture
def validator():
    tokenizer = WordTokenizer.fit(CONFIG["paraphrases"]["train"], **CONFIG["tokenizer"])
    return InstructionValidator(tokenizer, ValidatorConfig(**CONFIG["validator"]))


@pytest.mark.parametrize("instruction", list(Instruction))
def test_validator_accepts_train_and_held_out_wordings(validator, instruction):
    ego = EgoState(lane_index=1, speed_mps=20.0)
    scene = Scene(
        lane_count=3,
        speed_limit_mps=30.0,
        neighbors=(NeighborState(0, 10.1), NeighborState(1, 0.0), NeighborState(2, -10.1)),
    )
    for pool in CONFIG["paraphrases"].values():
        for phrase in pool[instruction]:
            assert validator.check(phrase.upper() + "!", ego, scene) == Decision(
                True, Reason.OK, instruction, 1.0
            )
    assert not validator.rejection_counts


@pytest.mark.parametrize(
    ("text", "ego", "scene", "reason", "parsed"),
    [
        (" ! ", EgoState(1, 20), Scene(3, 30), Reason.EMPTY, None),
        ("Fly immediately", EgoState(1, 20), Scene(3, 30), Reason.OUT_OF_VOCAB, None),
        (
            "Speed up " + "unknown " * 13,
            EgoState(1, 20),
            Scene(3, 30),
            Reason.OUT_OF_VOCAB,
            None,
        ),
        (
            "Shift left, speed up",
            EgoState(1, 20),
            Scene(3, 30),
            Reason.LOW_CONFIDENCE,
            None,
        ),
        ("Don't shift left", EgoState(1, 20), Scene(3, 30), Reason.OUT_OF_VOCAB, None),
        ("Lane", EgoState(1, 20), Scene(3, 30), Reason.LOW_CONFIDENCE, None),
        (
            "Speed up",
            EgoState(1, float("nan")),
            Scene(3, 30),
            Reason.INVALID_SCENE,
            Instruction.SPEED_UP,
        ),
        (
            "Speed up",
            EgoState(1, 20),
            Scene(3, float("inf")),
            Reason.INVALID_SCENE,
            Instruction.SPEED_UP,
        ),
        (
            "Shift left",
            EgoState(1, 20),
            Scene(3, 30, (NeighborState(0, float("nan")),)),
            Reason.INVALID_SCENE,
            Instruction.LANE_LEFT,
        ),
        ("Shift left", EgoState(0, 20), Scene(3, 30), Reason.NO_SUCH_LANE, Instruction.LANE_LEFT),
        ("Shift right", EgoState(2, 20), Scene(3, 30), Reason.NO_SUCH_LANE, Instruction.LANE_RIGHT),
        (
            "Shift left",
            EgoState(1, 20),
            Scene(3, 30, (NeighborState(0, -10),)),
            Reason.TARGET_LANE_OCCUPIED,
            Instruction.LANE_LEFT,
        ),
        (
            "Shift right",
            EgoState(1, 20),
            Scene(3, 30, (NeighborState(2, 7),)),
            Reason.TARGET_LANE_OCCUPIED,
            Instruction.LANE_RIGHT,
        ),
        ("Speed up", EgoState(1, 30), Scene(3, 30), Reason.AT_SPEED_LIMIT, Instruction.SPEED_UP),
        ("Slow down", EgoState(1, 6), Scene(3, 30), Reason.BELOW_MIN_SPEED, Instruction.SLOW_DOWN),
    ],
)
def test_validator_rejects_and_logs_reason(validator, caplog, text, ego, scene, reason, parsed):
    confidence = 0.0 if parsed is None else 1.0
    for _ in range(2):
        assert validator.check(text, ego, scene) == Decision(False, reason, parsed, confidence)
    assert validator.rejection_counts == {reason: 2}
    assert [record.getMessage() for record in caplog.records] == [
        f"Instruction rejected: {reason}",
        f"Instruction rejected: {reason}",
    ]
