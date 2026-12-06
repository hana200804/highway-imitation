from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from hwil.config import load_config
from hwil.language import Instruction, WordTokenizer
from hwil.language_dataset import LanguageWindowDataset
from hwil.language_open_loop import OpenLoopInstructions, score_language_split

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
