from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from hwil.config import load_config
from hwil.language import Instruction, WordTokenizer
from hwil.language_dataset import LanguageWindowDataset, load_language_artifacts
from hwil.language_open_loop import OpenLoopInstructions, score_language_split
from scripts.report_language import mcnemar_maneuvers

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "language.yaml")


def test_open_loop_uses_original_class_and_same_held_out_rows_in_all_modes(tmp_path):
    pools = CONFIG["paraphrases"]
    tokenizer = WordTokenizer.fit(pools["train"], **CONFIG["tokenizer"])
    labels = [Instruction.KEEP_LANE, Instruction.SPEED_UP, Instruction.SPEED_UP]
    path = tmp_path / "test.npz"
    np.savez(
        path,
        episode_id=[0, 1, 2],
        t=[4, 4, 4],
        instruction=labels,
        text=[pools["held_out"][label][0] for label in labels],
    )

    class Windows(list):
        raw_windows = SimpleNamespace(episode_id=np.arange(3), t=np.full(3, 4))
        normalizer = None

    class ZeroModel(torch.nn.Module):
        def forward(self, batch):
            return torch.zeros_like(batch["target"])

    windows = Windows(
        {"target": torch.tensor([[0.0, 0.0], [distance, 0.0]])} for distance in (2.0, 4.0, 8.0)
    )
    data = LanguageWindowDataset(windows, path, tokenizer, CONFIG, split="test", seed=0)
    loader = DataLoader(data, batch_size=3)
    normalizer = SimpleNamespace(denormalize_target=lambda values: values)
    batch = next(iter(loader))

    transform = OpenLoopInstructions(tokenizer, pools["held_out"], seed=0)
    random_batch = transform.apply(batch, "random")
    assert all(
        tokenizer.decode(ids.tolist())
        not in {phrase.lower() for phrase in pools["held_out"][label]}
        for ids, label in zip(random_batch["instr_tokens"], labels, strict=True)
    )
    assert not transform.apply(batch, "empty")["instr_mask"].any()
    assert "instr_tokens" not in transform.apply(batch, "no_language")
    for mode in ("correct", "random", "empty", "no_language"):
        result = score_language_split(
            ZeroModel(),
            loader,
            normalizer,
            split="test",
            mode=mode,
            seed=0,
        )
        assert result["KEEP_LANE"] == {"count": 1, "ade_m": 1.0, "fde_m": 2.0}
        assert result["SPEED_UP"] == {"count": 2, "ade_m": 3.0, "fde_m": 6.0}
        assert result["maneuvers"] == result["SPEED_UP"]


def test_exp24_reuses_raw_annotations_with_canonical_tokens_and_train_only_dropout(tmp_path):
    pools = CONFIG["paraphrases"]
    raw = WordTokenizer.fit(pools["train"], **CONFIG["tokenizer"])
    raw.save(tmp_path / "tokenizer.json")
    config = {
        "data": {"version": "v2-pixels"},
        "sequence": {"history_frames": 5, "prediction_steps": 10},
        "language": {"canonicalize_instructions": True, "instruction_dropout": 0.1},
    }
    snapshot = {**CONFIG, "data_version": "v2-pixels", "sequence": config["sequence"]}
    snapshot["split_file_sha256"] = "fixture"
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"config": snapshot}), encoding="utf-8")
    tokenizer, annotations = load_language_artifacts(tmp_path, config, "fixture")
    assert WordTokenizer.load(tmp_path / "tokenizer.json").to_dict() == raw.to_dict()
    assert annotations == snapshot

    label = Instruction.KEEP_LANE
    count = 48
    path = tmp_path / "train.npz"
    np.savez(
        path,
        episode_id=np.arange(count),
        t=np.full(count, 4),
        instruction=[label] * count,
        text=[pools["train"][label][1]] * count,
    )

    class Windows(list):
        raw_windows = SimpleNamespace(episode_id=np.arange(count), t=np.full(count, 4))
        normalizer = None

    windows = Windows({"target": torch.tensor([1.0, 0.0])} for _ in range(count))
    kwargs = {"seed": 42, "instruction_dropout": config["language"]["instruction_dropout"]}
    train = LanguageWindowDataset(windows, path, tokenizer, annotations, split="train", **kwargs)
    val = LanguageWindowDataset(windows, path, tokenizer, annotations, split="val", **kwargs)
    train.set_epoch(5)
    val.set_epoch(5)
    blank = [i for i in range(count) if not train[i]["instr_mask"].any()]
    assert 0 < len(blank) < count
    assert all(not train[i]["instr_tokens"].any() for i in blank)
    assert all(val[i]["instr_mask"].any() for i in range(count))
    train.set_epoch(5)
    assert blank == [i for i in range(count) if not train[i]["instr_mask"].any()]
    expected, mask = tokenizer.encode(pools["held_out"][label][0])
    torch.testing.assert_close(val[0]["instr_tokens"], torch.from_numpy(expected))
    torch.testing.assert_close(val[0]["instr_mask"], torch.from_numpy(mask))


def test_frozen_ablation_uses_each_raw_phrase_and_the_encoded_empty_string():
    paraphrases = CONFIG["paraphrases"]
    tokenizer = WordTokenizer.fit(paraphrases["train"], **CONFIG["tokenizer"])
    held_out = paraphrases["held_out"]
    raw_phrases = [text for texts in held_out.values() for text in texts]
    features = {text: torch.tensor([float(i)]) for i, text in enumerate(["", *raw_phrases])}
    label = Instruction.LANE_LEFT
    labels = list(Instruction)
    batch = {
        "instr_features": features[held_out[label][1]].unsqueeze(0),
        "instr_class": torch.tensor([labels.index(label)]),
    }
    transform = OpenLoopInstructions(tokenizer, held_out, seed=17, text_features=features)
    torch.testing.assert_close(
        transform.apply(batch, "correct")["instr_features"],
        features[held_out[label][1]].unsqueeze(0),
    )
    torch.testing.assert_close(
        transform.apply(batch, "empty")["instr_features"], features[""].unsqueeze(0)
    )
    other = transform.apply(batch, "random")["instr_features"][0]
    assert any(
        torch.equal(other, features[text]) for text in raw_phrases if text not in held_out[label]
    )


def test_mcnemar_compares_only_accepted_paired_maneuvers():
    rows = []
    for mode, follows in (
        ("correct", (True, True, False)),
        ("random", (False, True, True)),
        ("empty", (False, False, False)),
    ):
        for seed, followed in enumerate((*follows, True, True)):
            rows.append(
                {
                    "mode": mode,
                    "seed": str(seed),
                    "requested_instruction": "KEEP_LANE" if seed == 3 else "SPEED_UP",
                    "instruction_accepted": str(seed != 4),
                    "followed": str(followed),
                }
            )
    random, empty = mcnemar_maneuvers(rows)
    assert random["count"] == empty["count"] == 3
    assert (random["correct_only"], random["alternative_only"], random["p_value"]) == (1, 1, 1.0)
    assert (empty["correct_only"], empty["alternative_only"], empty["p_value"]) == (2, 0, 0.5)
