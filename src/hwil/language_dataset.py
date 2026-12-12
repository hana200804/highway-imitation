"""Join instruction annotations to trajectory windows and sample train paraphrases."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, WeightedRandomSampler

from hwil.config import Config, load_config
from hwil.language import Instruction, WordTokenizer

if TYPE_CHECKING:
    from hwil.dataset import WindowDataset

INSTRUCTIONS = tuple(Instruction)


def load_language_artifacts(
    language_dir: Path, config: Config, split_hash: str
) -> tuple[WordTokenizer, Config]:
    """Load and verify the tokenizer and annotation snapshot against the active split."""
    snapshot = load_config(language_dir / "config.yaml")["config"]
    if (
        snapshot["split_file_sha256"] != split_hash
        or snapshot["data_version"] != config["data"]["version"]
        or snapshot["sequence"] != config["sequence"]
    ):
        raise ValueError("Language annotations do not match the selected split or sequence")
    tokenizer = WordTokenizer.load(language_dir / "tokenizer.json")
    if (
        tokenizer.to_dict()
        != WordTokenizer.fit(snapshot["paraphrases"]["train"], **snapshot["tokenizer"]).to_dict()
    ):
        raise ValueError("Tokenizer does not match the annotation training vocabulary")
    if config.get("language", {}).get("canonicalize_instructions", False):
        tokenizer = tokenizer.with_canonical_commands(snapshot["paraphrases"]["train"])
    return tokenizer, snapshot


class LanguageWindowDataset(Dataset[dict[str, Any]]):
    """Wrap windows with fixed evaluation text and seeded epoch-wise training text."""

    def __init__(
        self,
        windows: "WindowDataset",
        annotation_path: Path,
        tokenizer: WordTokenizer,
        config: Config,
        *,
        split: str,
        seed: int,
        instruction_dropout: float = 0.0,
        text_features: dict[str, Tensor] | None = None,
    ) -> None:
        if not 0 <= instruction_dropout <= 1:
            raise ValueError("Instruction dropout must be between 0 and 1")
        pool = config["paraphrases"]["held_out" if split == "test" else "train"]
        with np.load(annotation_path, allow_pickle=False) as annotations:
            if not (
                np.array_equal(annotations["episode_id"], windows.raw_windows.episode_id)
                and np.array_equal(annotations["t"], windows.raw_windows.t)
            ):
                raise ValueError(f"Language annotations misaligned with windows: {annotation_path}")
            labels, texts = annotations["instruction"], annotations["text"]
        if labels.shape != (len(windows),) or texts.shape != labels.shape:
            raise ValueError(f"Invalid language annotation shapes: {annotation_path}")

        self.windows = windows
        self.normalizer = windows.normalizer
        self.tokenizer = tokenizer
        self.language_config = config
        self.text_features = text_features
        self.seed = seed
        self.labels = np.array([INSTRUCTIONS.index(Instruction(label)) for label in labels])
        self._phrases = [tuple(pool[label]) for label in INSTRUCTIONS]
        if any(
            text not in self._phrases[label] for label, text in zip(self.labels, texts, strict=True)
        ):
            raise ValueError(f"Annotation text outside its paraphrase pool: {annotation_path}")
        self._encodings = [
            [self.encode_text(text) for text in phrases] for phrases in self._phrases
        ]
        self._train = split == "train"
        self._instruction_dropout = instruction_dropout
        self._drop_instruction = np.zeros(len(windows), dtype=bool)
        self._empty = self.encode_text("")
        self._wording = np.array(
            [
                self._phrases[label].index(text)
                for label, text in zip(self.labels, texts, strict=True)
            ]
        )

    def set_epoch(self, epoch: int) -> None:
        if self._train:
            rng = np.random.default_rng([self.seed, epoch])
            counts = np.array([len(phrases) for phrases in self._phrases])
            self._wording = rng.integers(counts[self.labels])
            if self._instruction_dropout:
                self._drop_instruction = rng.random(len(self)) < self._instruction_dropout

    def __len__(self) -> int:
        return len(self.windows)

    def encode_text(self, text: str) -> dict[str, Tensor]:
        return encode_text(text, self.tokenizer, self.text_features)

    def __getitem__(self, index: int) -> dict[str, Any]:
        batch = self.windows[index]
        label = self.labels[index]
        instruction = (
            self._empty
            if self._drop_instruction[index]
            else self._encodings[label][self._wording[index]]
        )
        return {
            **batch,
            **instruction,
            "instr_class": int(label),
        }

    def sampler(self, power: float, seed: int) -> WeightedRandomSampler:
        """Assign each window weight count(class)**-power, with replacement."""
        if not np.isfinite(power) or power < 0:
            raise ValueError("Class sampling power must be finite and non-negative")
        counts = np.bincount(self.labels)
        weights = counts[self.labels].astype(float) ** -power
        return WeightedRandomSampler(
            weights, len(self), generator=torch.Generator().manual_seed(seed), replacement=True
        )


def encode_text(
    text: str, tokenizer: WordTokenizer, text_features: dict[str, Tensor] | None
) -> dict[str, Tensor]:
    """Encode an instruction string as cached text features or tokenizer token/mask tensors."""
    if text_features is not None:
        return {"instr_features": text_features[text]}
    tokens, mask = tokenizer.encode(text)
    return {"instr_tokens": torch.from_numpy(tokens), "instr_mask": torch.from_numpy(mask)}
