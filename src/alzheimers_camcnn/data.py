"""Image indexing, integrity checks and duplicate detection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
INDEX_COLUMNS = [
    "path", "relative_path", "class_name", "class_index",
    "width", "height", "channels", "sha256", "patient_id",
]


def index_folder(root: Path, class_dirs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Index ``root/<class>/*``. Returns (readable images, excluded files with reasons)."""
    root = Path(root)
    missing = [c for c in class_dirs if not (root / c).is_dir()]
    if missing:
        raise FileNotFoundError(f"missing class folders under {root}: {missing}")
    rows, excluded = [], []
    for class_index, name in enumerate(class_dirs):
        for path in sorted((root / name).iterdir()):
            relative = path.relative_to(root).as_posix()
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                excluded.append({"relative_path": relative, "reason": "not an image file"})
                continue
            try:
                raw = path.read_bytes()
                with Image.open(path) as image:
                    image.load()
                    width, height = image.size
                    channels = len(image.getbands())
            except (OSError, ValueError) as error:
                reason = f"unreadable: {type(error).__name__}"
                excluded.append({"relative_path": relative, "reason": reason})
                continue
            rows.append({
                "path": str(path), "relative_path": relative, "class_name": name,
                "class_index": class_index, "width": width, "height": height,
                "channels": channels, "sha256": hashlib.sha256(raw).hexdigest(),
                "patient_id": "",  # the source files carry no subject identifier
            })
    return (
        pd.DataFrame(rows, columns=INDEX_COLUMNS),
        pd.DataFrame(excluded, columns=["relative_path", "reason"]),
    )


def load_arrays(index: pd.DataFrame, size: tuple[int, int]) -> np.ndarray:
    """Load images as uint8 grayscale [N, H, W]."""
    out = np.empty((len(index), size[0], size[1]), dtype=np.uint8)
    for i, path in enumerate(index["path"]):
        with Image.open(path) as image:
            out[i] = np.asarray(image.convert("L").resize(size[::-1], Image.BILINEAR))
    return out


def signatures(images: np.ndarray, side: int = 32) -> np.ndarray:
    """Zero-mean unit-norm thumbnails; a dot product is then a Pearson correlation."""
    out = np.empty((len(images), side * side), dtype=np.float32)
    for i, image in enumerate(images):
        thumb = Image.fromarray(image).resize((side, side), Image.BILINEAR)
        out[i] = np.asarray(thumb, dtype=np.float32).ravel()
    out -= out.mean(axis=1, keepdims=True)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
    return out


def near_duplicate_groups(sigs: np.ndarray, threshold: float, chunk: int = 1024) -> np.ndarray:
    """Connected components of the graph 'correlation >= threshold'."""
    parent = list(range(len(sigs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(sigs), chunk):
        similarity = sigs[start:start + chunk] @ sigs.T
        for i, j in zip(*np.nonzero(similarity >= threshold)):
            a, b = find(int(i) + start), find(int(j))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(len(sigs))])
