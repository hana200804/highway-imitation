"""Measure per-class displacement under controlled changes to the instruction input."""

from collections.abc import Mapping
from random import Random

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from hwil.config import Config
from hwil.language import ABLATIONS, Instruction, WordTokenizer
from hwil.language_dataset import INSTRUCTIONS, LanguageWindowDataset, encode_text
from hwil.train import TargetNormalizer


class OpenLoopInstructions:
    """Deterministically replace each label with another class in the same wording pool."""

    def __init__(
        self,
        tokenizer: WordTokenizer,
        paraphrases: Config,
        seed: int,
        text_features: dict[str, Tensor] | None = None,
    ) -> None:
        self.rng = Random(seed)
        self.inputs = [
            [encode_text(phrase, tokenizer, text_features) for phrase in paraphrases[label]]
            for label in INSTRUCTIONS
        ]
        self.empty = encode_text("", tokenizer, text_features)
        self.alternatives = [
            tuple(j for j in range(len(INSTRUCTIONS)) if j != i) for i in range(len(INSTRUCTIONS))
        ]

    def apply(self, batch: Mapping[str, Tensor], mode: str) -> Mapping[str, Tensor]:
        if mode == "correct":
            return batch
        if mode == "no_language":
            return {key: value for key, value in batch.items() if not key.startswith("instr_")}
        if mode == "random":
            values = [
                self.rng.choice(self.inputs[self.rng.choice(self.alternatives[label])])
                for label in batch["instr_class"].tolist()
            ]
            replacements = {key: torch.stack([row[key] for row in values]) for key in self.empty}
        else:
            replacements = {key: value.expand_as(batch[key]) for key, value in self.empty.items()}
        return {**batch, **replacements}


@torch.inference_mode()
def score_language_split(
    model: nn.Module,
    loader: DataLoader,
    normalizer: TargetNormalizer,
    *,
    split: str,
    mode: str,
    seed: int,
    device: str = "cpu",
) -> dict[str, dict[str, float | int]]:
    """Score errors in metres and group by the original label across all modes."""
    dataset = loader.dataset
    if not isinstance(dataset, LanguageWindowDataset) or mode not in ABLATIONS:
        raise ValueError("Expected a labelled dataset and a valid instruction ablation")
    paraphrases = dataset.language_config["paraphrases"]["held_out" if split == "test" else "train"]
    inputs = OpenLoopInstructions(dataset.tokenizer, paraphrases, seed, dataset.text_features)
    model.eval()
    counts = torch.zeros(len(INSTRUCTIONS), dtype=torch.long)
    sums = torch.zeros(len(INSTRUCTIONS), 2, dtype=torch.float64)
    for batch in loader:
        label = batch["instr_class"]
        model_inputs = inputs.apply(batch, mode)
        if device != "cpu":
            model_inputs = {
                key: value.to(device)
                for key, value in model_inputs.items()
                if isinstance(value, Tensor)
            }
        pred = normalizer.denormalize_target(model(model_inputs).cpu())
        target = normalizer.denormalize_target(batch["target"])
        errors = torch.linalg.vector_norm(pred - target, dim=-1)
        counts += torch.bincount(label, minlength=len(INSTRUCTIONS))
        sums.index_add_(0, label, torch.stack((errors.mean(-1), errors[:, -1]), dim=1).double())
    if not counts.sum():
        raise ValueError("The evaluation loader yielded no samples")

    groups = {label.value: [i] for i, label in enumerate(INSTRUCTIONS)}
    groups["all"] = list(range(len(INSTRUCTIONS)))
    groups["maneuvers"] = [
        i for i, label in enumerate(INSTRUCTIONS) if label != Instruction.KEEP_LANE
    ]
    scores = {}
    for group, indices in groups.items():
        count = int(counts[indices].sum())
        if count:
            ade_m, fde_m = (sums[indices].sum(dim=0) / count).tolist()
            scores[group] = {"count": count, "ade_m": ade_m, "fde_m": fde_m}
    return scores
