"""Deterministic episode-level train/val/test splitting, leakage checks, and JSON I/O."""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path

import numpy as np

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")
type EpisodeId = str | int


class EpisodeSplit(dict[str, list[EpisodeId]]):
    """Dictionary of ``train``/``val``/``test`` episode ID lists with split provenance."""

    seed: int | None
    fractions: tuple[float, float, float] | None
    preserve_splits_from: str | None
    reference_split_sha256: str | None

    def __init__(
        self,
        splits: Mapping[str, Sequence[EpisodeId]],
        *,
        seed: int | None = None,
        fractions: tuple[float, float, float] | None = None,
        preserve_splits_from: str | None = None,
        reference_split_sha256: str | None = None,
    ) -> None:
        ordered: dict[str, list[EpisodeId]] = {}
        for name in SPLIT_NAMES:
            if name in splits:
                ordered[name] = list(splits[name])
        for key, value in splits.items():
            if key not in ordered:
                ordered[key] = list(value)
        super().__init__(ordered)
        self.seed = seed
        self.fractions = fractions
        self.preserve_splits_from = preserve_splits_from
        self.reference_split_sha256 = reference_split_sha256

    def copy(self) -> "EpisodeSplit":
        return EpisodeSplit(
            self,
            seed=self.seed,
            fractions=self.fractions,
            preserve_splits_from=self.preserve_splits_from,
            reference_split_sha256=self.reference_split_sha256,
        )


def _normalize_episode_id(episode_id: object) -> EpisodeId:
    if isinstance(episode_id, bool):
        raise ValueError("Episode IDs must be strings or integers, not booleans")
    if isinstance(episode_id, (int, np.integer)):
        return int(episode_id)
    if isinstance(episode_id, (str, np.str_)):
        return str(episode_id)
    raise ValueError(f"Unsupported episode ID type: {type(episode_id).__name__}")


def _episode_key(episode_id: object) -> EpisodeId:
    value = _normalize_episode_id(episode_id)
    if isinstance(value, str):
        suffix = value.rsplit("_", 1)[-1]
        if suffix.isdecimal():
            return int(suffix)
    return value


def parse_episode_int_id(episode_id: EpisodeId) -> int:
    """Return the integer identifier stored in episode windows and annotations."""
    key = _episode_key(episode_id)
    if not isinstance(key, int):
        raise ValueError(f"Cannot parse integer episode_id from {episode_id!r}")
    return key


def episode_file(dataset_dir: Path, episode_id: EpisodeId) -> Path:
    """Build the same episode filename for window and annotation loading."""
    value = _normalize_episode_id(episode_id)
    stem = value if isinstance(value, str) else f"episode_{value:06d}"
    return dataset_dir / f"{stem}.npz"


def _validate_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return int(seed)


def _validate_fractions(fractions: Sequence[float]) -> tuple[float, float, float]:
    if isinstance(fractions, (str, bytes)) or len(fractions) != 3:
        raise ValueError("fractions must be a 3-element sequence for (train, val, test)")
    parsed = tuple(float(f) for f in fractions)
    if any(not math.isfinite(f) or f < 0.0 for f in parsed):
        raise ValueError(f"fractions must be finite and non-negative, got {parsed}")
    if not math.isclose(sum(parsed), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"fractions must sum to 1.0, got {parsed} (sum={sum(parsed)})")
    return (parsed[0], parsed[1], parsed[2])


def _compute_split_sizes(total: int, fractions: tuple[float, float, float]) -> tuple[int, int, int]:
    """Apportion ``total`` episodes using Hamilton's largest-remainder method.

    Exact decimal quotas ``q_i = total * w_i / sum(w)`` are floored first; any remaining
    episodes ``total - sum(floor(q_i))`` are assigned one each to the splits with the
    largest fractional remainders ``q_i - floor(q_i)``, breaking ties in ``(train, val,
    test)`` order. Every split size stays within ``[floor(q_i), ceil(q_i)]``.
    """
    weights = [Decimal(str(f)) for f in fractions]
    weight_sum = sum(weights)
    quotas = [(Decimal(total) * w) / weight_sum for w in weights]
    counts = [int(q) for q in quotas]
    remainders = [q - Decimal(c) for q, c in zip(quotas, counts, strict=True)]

    missing = total - sum(counts)
    priority = sorted(range(3), key=lambda idx: (-remainders[idx], idx))
    for idx in priority[:missing]:
        counts[idx] += 1
    return (counts[0], counts[1], counts[2])


def assert_no_leakage(split: Mapping[str, Sequence[EpisodeId]]) -> None:
    """Raise ``ValueError`` if ``split`` has invalid keys, duplicates, or cross-split overlap."""
    if not isinstance(split, Mapping):
        raise ValueError("split must be a mapping of split names to episode ID sequences")
    if set(split.keys()) != set(SPLIT_NAMES):
        raise ValueError(f"split must have keys {set(SPLIT_NAMES)}, got {set(split.keys())}")

    sets_by_name: dict[str, set[EpisodeId]] = {}
    for name in SPLIT_NAMES:
        raw_items = split[name]
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            raise ValueError(f"split[{name!r}] must be a sequence of episode IDs")
        items = [_episode_key(item) for item in raw_items]
        unique = set(items)
        if len(unique) != len(items):
            raise ValueError(f"Duplicate episode IDs within split {name!r}")
        sets_by_name[name] = unique

    for i, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[i + 1 :]:
            overlap = sets_by_name[first] & sets_by_name[second]
            if overlap:
                sample = sorted(repr(x) for x in overlap)
                raise ValueError(
                    f"Episode leakage between {first!r} and {second!r}: {', '.join(sample)}"
                )


def assert_episode_files_disjoint(
    dataset_dir: Path, split: Mapping[str, Sequence[EpisodeId]]
) -> None:
    """Reject path aliases, including hard links with different numeric IDs."""
    assert_no_leakage(split)
    files: set[tuple[int, int] | Path] = set()
    for name in SPLIT_NAMES:
        for episode_id in split[name]:
            path = episode_file(dataset_dir, episode_id).resolve(strict=True)
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino) if stat.st_ino else path
            if identity in files:
                raise ValueError(f"Episode file leakage at {name!r}: {path.name}")
            files.add(identity)


def split_episodes(
    episode_ids: Iterable[EpisodeId],
    fractions: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    *,
    preserve: Mapping[str, Sequence[EpisodeId]] | None = None,
) -> EpisodeSplit:
    """Deterministically partition ``episode_ids`` into ``train``, ``val``, and ``test``.

    Rounding rule
    -------------
    Split sizes are computed via Hamilton's largest-remainder method in exact decimal
    arithmetic: each split first receives ``floor(N * f_i)`` episodes, and the remaining
    ``N - sum(floor(N * f_i))`` episodes go one apiece to the splits with the largest
    fractional remainders, breaking ties in ``("train", "val", "test")`` order.

    Shuffling uses an isolated ``numpy.random.default_rng(seed)`` instance so global RNG
    state is neither read nor mutated.

    If ``preserve`` is provided, keep its episodes in their original splits and shuffle
    the remaining episodes into the quota slots.
    """
    if isinstance(episode_ids, (str, bytes)):
        raise ValueError("episode_ids must be an iterable of episode IDs, not a string")
    ids = [_normalize_episode_id(ep_id) for ep_id in episode_ids]
    if not ids:
        raise ValueError("episode_ids must not be empty")
    ids_by_key = {_episode_key(item): item for item in ids}
    if len(ids_by_key) != len(ids):
        raise ValueError("episode_ids must contain unique episode IDs")

    validated_fractions = _validate_fractions(fractions)
    validated_seed = _validate_seed(seed)
    sizes = _compute_split_sizes(len(ids), validated_fractions)
    partitions: dict[str, list[EpisodeId]] = {name: [] for name in SPLIT_NAMES}
    if preserve is not None:
        assert_no_leakage(preserve)
        reserved = {_episode_key(item) for items in preserve.values() for item in items}
        if not reserved <= ids_by_key.keys():
            raise ValueError("Preserved episode IDs are missing from the expanded dataset")
        partitions = {
            name: [ids_by_key[_episode_key(item)] for item in preserve[name]]
            for name in SPLIT_NAMES
        }
        ids = [item for item in ids if _episode_key(item) not in reserved]

    rng = np.random.default_rng(validated_seed)
    permutation = rng.permutation(len(ids))
    shuffled = [ids[int(idx)] for idx in permutation]

    start = 0
    for name, size in zip(SPLIT_NAMES, sizes, strict=True):
        slots = size - len(partitions[name])
        if slots < 0:
            raise ValueError(f"Preserved episodes exceed the {name!r} split quota")
        partitions[name].extend(shuffled[start : start + slots])
        start += slots
    result = EpisodeSplit(partitions, seed=validated_seed, fractions=validated_fractions)
    assert_no_leakage(result)
    return result


def _reference_fields(version: object, digest: object) -> dict[str, str]:
    if version is None and digest is None:
        return {}
    if (
        not isinstance(version, str)
        or not version
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("Preserved split provenance requires a dataset version and SHA-256")
    return {"preserve_splits_from": version, "reference_split_sha256": digest}


def save_split(
    split: Mapping[str, Sequence[EpisodeId]],
    path: str | Path,
    *,
    seed: int | None = None,
    fractions: Sequence[float] | None = None,
    preserve_splits_from: str | None = None,
    reference_split_sha256: str | None = None,
) -> Path:
    """Validate and write a split with its settings and optional reference provenance."""
    assert_no_leakage(split)

    recorded_seed = getattr(split, "seed", None) if seed is None else seed
    if recorded_seed is not None:
        recorded_seed = _validate_seed(recorded_seed)

    raw_fractions = getattr(split, "fractions", None) if fractions is None else fractions
    recorded_fractions = (
        list(_validate_fractions(raw_fractions)) if raw_fractions is not None else None
    )
    provenance = _reference_fields(
        getattr(split, "preserve_splits_from", None)
        if preserve_splits_from is None
        else preserve_splits_from,
        getattr(split, "reference_split_sha256", None)
        if reference_split_sha256 is None
        else reference_split_sha256,
    )

    payload = {
        "seed": recorded_seed,
        "fractions": recorded_fractions,
        **provenance,
        **{name: [_normalize_episode_id(ep_id) for ep_id in split[name]] for name in SPLIT_NAMES},
    }

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target


def load_split(path: str | Path, *, dataset_dir: Path | None = None) -> EpisodeSplit:
    """Check an episode split and optionally verify that its files are distinct."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    missing = {"seed", "fractions", *SPLIT_NAMES} - set(raw.keys())
    if missing:
        raise ValueError(f"Split JSON in {path} is missing keys: {sorted(missing)}")

    seed = None if raw["seed"] is None else _validate_seed(raw["seed"])
    fractions = None if raw["fractions"] is None else _validate_fractions(raw["fractions"])

    splits: dict[str, list[EpisodeId]] = {}
    for name in SPLIT_NAMES:
        value = raw[name]
        if isinstance(value, (str, bytes)) or not isinstance(value, list):
            raise ValueError(f"Expected JSON list for {name!r} in {path}")
        splits[name] = [_normalize_episode_id(item) for item in value]

    provenance = _reference_fields(
        raw.get("preserve_splits_from"), raw.get("reference_split_sha256")
    )
    result = EpisodeSplit(splits, seed=seed, fractions=fractions, **provenance)
    if dataset_dir is None:
        assert_no_leakage(result)
    else:
        assert_episode_files_disjoint(dataset_dir, result)
    return result
