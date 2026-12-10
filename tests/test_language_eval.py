from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hwil.config import load_config
from hwil.data import collect_episode, load_data_config
from hwil.dataset import Normalizer, WindowDataset
from hwil.eval import evaluate_episode
from hwil.language import (
    ABLATIONS,
    EgoState,
    Instruction,
    InstructionValidator,
    NeighborState,
    Reason,
    Scene,
    ValidatorConfig,
    WordTokenizer,
)
from hwil.language_eval import BenchmarkInstructionValidator, InstructionRollout
from scripts import eval_language
from scripts.eval_closed_loop import load_eval_config
from scripts.eval_language import PROBES, prepare_probe

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def rollout(source, mode="correct"):
    config = load_config(CONFIGS / "language.yaml")
    pools = config["paraphrases"]
    tokenizer = WordTokenizer.fit(pools["train"], **config["tokenizer"])
    validator = InstructionValidator(tokenizer, ValidatorConfig(**config["validator"]))
    return InstructionRollout(
        source,
        validator,
        pools["held_out"],
        mode=mode,
        seed=42,
        response_steps=2,
        speed_delta_mps=1,
    )


@pytest.mark.parametrize(
    ("phrase", "ego", "scene", "reason"),
    [
        ("Shift left", EgoState(0, 20), Scene(3, 30), "NO_SUCH_LANE"),
        (
            "Shift left",
            EgoState(1, 20),
            Scene(3, 30, (NeighborState(0, -5),)),
            "TARGET_LANE_OCCUPIED",
        ),
        ("Speed up", EgoState(1, 30), Scene(3, 30), "AT_SPEED_LIMIT"),
        ("xyzzy", EgoState(1, 20), Scene(3, 30), "OUT_OF_VOCAB"),
        ("", EgoState(1, 20), Scene(3, 30), "EMPTY"),
    ],
)
def test_rejected_request_is_replaced_before_inference(monkeypatch, phrase, ego, scene, reason):
    monkeypatch.setattr("hwil.language_eval.instruction_scene", lambda env: (ego, scene))
    request = rollout(lambda env: phrase)
    expected, mask = request.validator.tokenizer.encode(request.fallback_text)
    for step in (5, 6):
        batch = {}
        request.before_predict(None, step, batch)
        np.testing.assert_array_equal(batch["instr_tokens"][0], expected)
        np.testing.assert_array_equal(batch["instr_mask"][0], mask)
    assert request.validator.rejection_counts == {reason: 1}
    assert request.metrics()["instruction_reason"] == reason
    assert request.metrics()["input_instruction"] == Instruction.KEEP_LANE
    assert request.metrics()["followed"] is None


@pytest.mark.parametrize("mode", ["correct", "random", "empty", "no_language"])
def test_ablation_scores_the_requested_lane(monkeypatch, mode):
    start = EgoState(1, 20)
    monkeypatch.setattr("hwil.language_eval.instruction_scene", lambda env: (start, Scene(3, 30)))
    request = rollout(lambda env: "Shift left", mode)
    ego = SimpleNamespace(lane_index=("0", "1", 0), speed=20, crashed=False, on_road=True)
    env = SimpleNamespace(vehicle=ego)
    batch = {}
    request.before_predict(env, 5, batch)
    if mode == "empty":
        assert not batch["instr_mask"].any()
    if mode == "no_language":
        assert not batch
    if mode == "random":
        assert request.metrics()["input_instruction"] != Instruction.LANE_LEFT
    request.after_step(env)
    assert request.metrics()["followed"] is True
    assert not request.validator.rejection_counts


def test_canonical_checkpoint_feeds_train_tokens_for_held_out_rollout(monkeypatch):
    config = load_config(CONFIGS / "language.yaml")
    pools = config["paraphrases"]
    raw = WordTokenizer.fit(pools["train"], **config["tokenizer"])
    tokenizer = WordTokenizer.from_dict(raw.with_canonical_commands(pools["train"]).to_dict())
    monkeypatch.setattr(
        "hwil.language_eval.instruction_scene", lambda env: (EgoState(1, 20), Scene(3, 30))
    )
    held_out = pools["held_out"][Instruction.KEEP_LANE][0]
    request = InstructionRollout(
        lambda env: held_out,
        InstructionValidator(tokenizer),
        pools["held_out"],
        mode="correct",
        seed=0,
        response_steps=20,
        speed_delta_mps=1.0,
    )
    batch = {}
    request.before_predict(None, 6, batch)
    ids, mask = raw.encode(pools["train"][Instruction.KEEP_LANE][0])
    np.testing.assert_array_equal(batch["instr_tokens"][0], ids)
    np.testing.assert_array_equal(batch["instr_mask"][0], mask)
    assert request.metrics()["instruction_text"] == held_out
    assert request.metrics()["instruction_accepted"]


def test_frozen_rollout_uses_benchmark_label_and_raw_embedding(monkeypatch):
    pools = load_config(CONFIGS / "language.yaml")["paraphrases"]
    tokenizer = WordTokenizer.fit(pools["train"], max_length=12)
    held_out = {**pools["held_out"], Instruction.LANE_LEFT: ["leftwards please"]}
    validator = BenchmarkInstructionValidator(tokenizer, ValidatorConfig(), held_out)
    expected = torch.tensor([0.1, 0.8])
    features = {
        "leftwards please": expected,
        held_out[Instruction.KEEP_LANE][0]: torch.zeros(2),
    }
    monkeypatch.setattr(
        "hwil.language_eval.instruction_scene", lambda env: (EgoState(1, 20), Scene(3, 30))
    )
    rollout = InstructionRollout(
        lambda env: "leftwards please",
        validator,
        held_out,
        mode="correct",
        seed=0,
        response_steps=5,
        speed_delta_mps=1.0,
        text_features=features,
    )
    batch = {}
    rollout.before_predict(None, 6, batch)
    assert set(batch) == {"instr_features"}
    torch.testing.assert_close(batch["instr_features"][0], expected)
    assert rollout.metrics()["requested_instruction"] == Instruction.LANE_LEFT


def test_benchmark_validator_converts_yaml_string_labels_to_instruction():
    config = load_config(CONFIGS / "language.yaml")
    held_out = config["paraphrases"]["held_out"]
    assert all(type(key) is str for key in held_out)
    tokenizer = WordTokenizer.fit(config["paraphrases"]["train"], **config["tokenizer"])
    validator = BenchmarkInstructionValidator(tokenizer, ValidatorConfig(), held_out)
    phrase = held_out["LANE_LEFT"][0]
    decision = validator.assess(phrase, EgoState(1, 20), Scene(3, 30))
    assert decision.accepted
    assert type(decision.parsed_instruction) is Instruction
    assert decision.parsed_instruction is Instruction.LANE_LEFT
    with pytest.raises(ValueError, match="NOT_A_LABEL"):
        BenchmarkInstructionValidator(tokenizer, ValidatorConfig(), {"NOT_A_LABEL": ["bad"]})


@pytest.mark.parametrize("modes", [None, ("correct",), ("no_language", "random"), ()])
def test_closed_loop_rows_runs_only_requested_modes(monkeypatch, modes):
    config = load_config(CONFIGS / "eval_language.yaml")
    config.update(load_eval_config(CONFIGS / "eval_closed_loop.yaml"))
    config["closed_loop"]["checkpoint_seed"] = 2
    language = load_config(CONFIGS / "language.yaml")
    tokenizer = WordTokenizer.fit(language["paraphrases"]["train"], **language["tokenizer"])
    checkpoint = {
        "tokenizer": tokenizer.to_dict(),
        "run_config": {"language": {"annotations": language}},
    }
    models = {"language": object(), "baseline": object()}
    monkeypatch.setattr(eval_language, "load_pair", lambda *args: (models, checkpoint))
    calls = []

    def evaluate(config, seed, policy, *, instruction_source, prepare_env):
        calls.append((seed, instruction_source.mode, policy[0]))
        return {"followed": True}

    monkeypatch.setattr(eval_language, "evaluate_episode", evaluate)
    seeds = range(100000, 100002)
    options = {} if modes is None else {"modes": modes}
    rows = list(eval_language.closed_loop_rows({2: {}}, config, None, seeds, **options))
    expected = [(seed, mode) for seed in seeds for mode in (ABLATIONS if modes is None else modes)]
    assert [(row["seed"], row["mode"]) for row in rows] == expected
    assert all(row["training_seed"] == 2 for row in rows)
    assert calls == [
        (seed, mode, models["baseline" if mode == "no_language" else "language"])
        for seed, mode in expected
    ]


@pytest.fixture(scope="module")
def normalizer():
    data = load_data_config(CONFIGS / "data_v1.yaml")
    data["env"]["config"].update(duration=3, vehicles_count=0)
    windows = WindowDataset([(3, collect_episode(data, seed=3).arrays)])
    return Normalizer.fit(windows.raw_windows)


@pytest.mark.smoke
@pytest.mark.parametrize("reason", PROBES)
def test_closed_loop_passes_only_fallback_to_model(reason, normalizer):
    evaluation = load_eval_config(CONFIGS / "eval_closed_loop.yaml")
    normal = evaluation["traffic_envs"]["normal"]
    env = {
        **normal,
        "config": {
            **normal["config"],
            "duration": 1.2,
            "vehicles_count": 0,
            "initial_lane_id": 0 if reason == Reason.NO_SUCH_LANE else 1,
            "action": evaluation["learned_action"],
        },
    }
    request = rollout(lambda env: PROBES[reason])
    expected, mask = request.validator.tokenizer.encode(request.fallback_text)
    seen = []

    class RecordingModel(torch.nn.Module):
        def forward(self, batch):
            np.testing.assert_array_equal(batch["instr_tokens"][0], expected)
            np.testing.assert_array_equal(batch["instr_mask"][0], mask)
            seen.append(batch)
            return torch.zeros(1, 10, 2)

    row = evaluate_episode(
        {**evaluation, "env": env},
        100000,
        (RecordingModel(), normalizer),
        instruction_source=request,
        prepare_env=lambda env: prepare_probe(env, reason=reason, gap=5),
    )
    assert len(seen) == 2
    assert row["instruction_step"] == 5
    assert row["instruction_reason"] == reason
