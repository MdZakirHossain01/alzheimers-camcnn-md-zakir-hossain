"""Configuration loading."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a mapping")
    return data


def load_project(path: str | Path = "configs/project.yaml") -> dict:
    cfg = load_yaml(path)
    ds = cfg["dataset"]
    if len(ds["class_dirs"]) != len(ds["class_names"]):
        raise ValueError("class_dirs and class_names differ in length")
    return cfg
