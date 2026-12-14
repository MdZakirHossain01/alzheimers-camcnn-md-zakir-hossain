"""Leakage-aware splits."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def grouped_fold(
    labels: np.ndarray, groups: np.ndarray, fold: int, folds: int = 5, seed: int = 42
) -> dict[str, np.ndarray]:
    """Split whole groups, class by class. Test = fold k, validation = fold k+1.

    A class with fewer groups than folds cannot fill all three partitions. It gets one
    group in test (rotating with ``fold``), the others in training and none in validation.
    """
    if not 0 <= fold < folds:
        raise ValueError(f"fold must be in [0, {folds})")
    rng = np.random.default_rng(seed)
    parts: dict[str, list] = {"train": [], "val": [], "test": []}
    for label in np.unique(labels):
        ids = rng.permutation(np.unique(groups[labels == label]))
        if len(ids) < 2:
            raise ValueError(f"class {label} has a single group; no leakage-free test exists")
        if len(ids) < folds:
            test, val = ids[[fold % len(ids)]], ids[:0]
        else:
            chunks = np.array_split(ids, folds)
            test, val = chunks[fold], chunks[(fold + 1) % folds]
        parts["test"].extend(test)
        parts["val"].extend(val)
        parts["train"].extend(np.setdiff1d(ids, np.concatenate([test, val])))
    return {name: np.flatnonzero(np.isin(groups, ids)) for name, ids in parts.items()}


def random_image_split(labels: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    """Stratified 80/10/10 image-level split. LEAKY on augmented data, used to show it."""
    indices = np.arange(len(labels))
    train, rest = train_test_split(indices, test_size=0.2, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=labels[rest], random_state=seed)
    return {"train": train, "val": val, "test": test}


def assert_disjoint(split: dict[str, np.ndarray], groups: np.ndarray | None = None) -> None:
    names = list(split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.intersect1d(split[a], split[b]).size:
                raise AssertionError(f"image overlap between {a} and {b}")
            if groups is not None and np.intersect1d(groups[split[a]], groups[split[b]]).size:
                raise AssertionError(f"group overlap between {a} and {b}")
