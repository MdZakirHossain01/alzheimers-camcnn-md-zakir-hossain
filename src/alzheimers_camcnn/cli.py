"""Command line: validate, train, experiments, evaluate, report."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, load_project, load_yaml
from .data import index_folder, load_arrays, near_duplicate_groups, signatures
from .evaluate import bootstrap_ci, metrics_from_probabilities
from .splits import assert_disjoint, grouped_fold, random_image_split

ABLATIONS = {
    "no_attention": {"attention": False},
    "no_mask_loss": {"losses": {"lambda_sm": 0.0}},
    "no_similarity_loss": {"losses": {"lambda_cns": 0.0}},
    "no_rank_loss": {"losses": {"lambda_rank": 0.0}},
    "entropy_fusion": {"fusion": "entropy"},
}
PROTOCOLS = ("original", "augmented")


def run_id(protocol: str, model: str, fold: int, ablation: str | None = None) -> str:
    suffix = f"__{ablation}" if ablation else ""
    return f"{protocol}__{model}__fold{fold}{suffix}"


def camcnn_config(ablation: str | None = None) -> dict:
    cfg = load_yaml("configs/camcnn.yaml")
    if ablation:
        change = ABLATIONS[ablation]
        cfg = {**cfg, **{k: v for k, v in change.items() if k != "losses"},
               "losses": {**cfg["losses"], **change.get("losses", {})}}
    return cfg


def load_dataset(project: dict, protocol: str):
    """Index and cache one of the two image folders. Returns (index, uint8 images)."""
    ds = project["dataset"]
    folder = ds["original_dir"] if protocol == "original" else ds["augmented_dir"]
    index_path = ROOT / "artifacts" / "manifests" / f"index_{protocol}.csv"
    cache = ROOT / "data" / "interim" / f"{protocol}.npy"
    if index_path.exists() and cache.exists():
        return pd.read_csv(index_path), np.load(cache)
    index, excluded = index_folder(ROOT / ds["root"] / folder, ds["class_dirs"])
    images = load_arrays(index, tuple(ds["image_size"]))
    index_path.parent.mkdir(parents=True, exist_ok=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    index.drop(columns=["path"]).to_csv(index_path, index=False)
    excluded.to_csv(index_path.with_name(f"excluded_{protocol}.csv"), index=False)
    np.save(cache, images)
    return index.drop(columns=["path"]), images


def make_split(project: dict, protocol: str, index: pd.DataFrame, images, fold: int):
    """Return (split, groups). Groups are None for the deliberately leaky protocol."""
    labels = index["class_index"].to_numpy()
    seed = project["training"]["seed"]
    if protocol == "augmented":
        split = random_image_split(labels, seed)
        assert_disjoint(split)
        return split, None
    cache = ROOT / "artifacts" / "manifests" / "groups_original.npy"
    if cache.exists():
        groups = np.load(cache)
    else:
        threshold = project["evaluation"]["near_duplicate_correlation"]
        groups = near_duplicate_groups(signatures(images), threshold)
        np.save(cache, groups)
    split = grouped_fold(labels, groups, fold, project["training"]["folds"], seed)
    assert_disjoint(split, groups)
    return split, groups


def nearest_train_similarity(sigs: np.ndarray, split: dict, device: str) -> np.ndarray:
    """For every test image, the highest correlation with any training image."""
    import torch

    train = torch.from_numpy(sigs[split["train"]]).to(device)
    test = torch.from_numpy(sigs[split["test"]]).to(device)
    out = [(test[i:i + 512] @ train.T).amax(1).cpu() for i in range(0, len(test), 512)]
    return torch.cat(out).numpy()


def validate(_args) -> None:
    """Data audit: integrity, duplicates, split disjointness, train-test similarity."""
    import torch

    project = load_project()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifests = ROOT / "artifacts" / "manifests"
    tables = ROOT / "tables"
    tables.mkdir(exist_ok=True)
    quality, distribution, split_rows = [], [], []
    for protocol in PROTOCOLS:
        index, images = load_dataset(project, protocol)
        split, groups = make_split(project, protocol, index, images, 0)
        similarity = nearest_train_similarity(signatures(images), split, device)
        excluded = pd.read_csv(manifests / f"excluded_{protocol}.csv")
        quality.append({
            "folder": protocol, "images": len(index), "excluded_files": len(excluded),
            "sizes": ";".join(sorted({f"{w}x{h}" for w, h in zip(index.width, index.height)})),
            "exact_duplicate_files": int(index.sha256.duplicated().sum()),
            "inferred_blocks": int(len(np.unique(groups))) if groups is not None else "",
            "block_sizes": (";".join(map(str, np.unique(np.unique(groups, return_counts=True)[1])))
                            if groups is not None else ""),
            "test_files_identical_to_a_train_file": int(
                index.sha256.iloc[split["test"]].isin(index.sha256.iloc[split["train"]]).sum()),
            # for protocol A this is zero by construction of the blocks
            "test_images_with_train_neighbour_r_ge_0.99": float((similarity >= 0.99).mean()),
            "median_nearest_train_correlation": float(np.median(similarity)),
        })
        counts = index.class_name.value_counts()
        for name, label in zip(project["dataset"]["class_dirs"],
                               project["dataset"]["class_names"]):
            distribution.append({"folder": protocol, "class": label, "images": int(counts[name])})
        for part, indices in split.items():
            per_class = np.bincount(index.class_index.to_numpy()[indices], minlength=4)
            split_rows.append({"folder": protocol, "partition": part, "images": len(indices),
                               **dict(zip(project["dataset"]["class_dirs"], per_class))})
        manifest = index[["relative_path", "class_index", "sha256"]].copy()
        manifest["partition"] = ""
        for part, indices in split.items():
            manifest.loc[indices, "partition"] = part
        manifest.to_csv(manifests / f"split_{protocol}_fold0.csv", index=False)
    ds = project["dataset"]
    pd.DataFrame([{k: ds[k] for k in ("name", "source_url", "download_date", "license",
                                      "archive_sha256")}]).to_csv(
        tables / "table_01_dataset_provenance.csv", index=False)
    pd.DataFrame(distribution).to_csv(tables / "table_02_class_distribution.csv", index=False)
    pd.DataFrame(quality).to_csv(tables / "table_03_image_quality_and_duplicates.csv", index=False)
    pd.DataFrame(split_rows).to_csv(tables / "table_04_split_manifest_summary.csv", index=False)
    index, images = load_dataset(project, "original")
    _, groups = make_split(project, "original", index, images, 0)
    blocks = index.assign(block=groups).groupby(["class_name", "block"]).size()
    blocks.groupby("class_name").agg(["count", "min", "max"]).rename(
        columns={"count": "blocks", "min": "smallest", "max": "largest"}).to_csv(
        tables / "table_14_inferred_blocks_per_class.csv")
    print(pd.DataFrame(quality).T.to_string())


def run_one(project: dict, protocol: str, model_name: str, fold: int = 0,
            ablation: str | None = None, epochs: int | None = None, force: bool = False,
            data=None) -> Path:
    """Train on one split, evaluate the restored best epoch on test once, save everything."""
    import torch

    from .models import build_model
    from .train import predict, set_seed, train_model

    name = run_id(protocol, model_name, fold, ablation)
    metrics_path = ROOT / "artifacts" / "metrics" / f"{name}.json"
    if metrics_path.exists() and not force:
        print(f"skip {name} (exists)")
        return metrics_path
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index, images = data or load_dataset(project, protocol)
    split, groups = make_split(project, protocol, index, images, fold)
    labels = index.class_index.to_numpy()
    train_cfg = project["training"]
    set_seed(train_cfg["seed"])
    cfg = camcnn_config(ablation)
    model = build_model(model_name, cfg)
    checkpoint = None
    if model_name == "camcnn" and fold == 0 and not ablation:  # other weights are not kept
        checkpoint = ROOT / "artifacts" / "checkpoints" / f"{name}.pt"
    tensor = torch.from_numpy(images)
    if epochs is None and protocol == "augmented":
        epochs = train_cfg["augmented_protocol_epochs"]
    print(f"== {name}", flush=True)
    history = train_model(
        model, tensor, labels, split, train_cfg, project["augmentation"], cfg["losses"],
        device=device, epochs=epochs, checkpoint=checkpoint,
        log=lambda line: print(line, flush=True))
    prob = predict(model, tensor, split["test"], device)
    y_test = labels[split["test"]]
    result = metrics_from_probabilities(y_test, prob)
    resamples = project["evaluation"]["bootstrap_resamples"]
    test_groups = None if groups is None else groups[split["test"]]
    for metric in ("accuracy", "macro_f1"):
        result[f"{metric}_ci95"] = bootstrap_ci(
            y_test, prob, metric, resamples, groups=test_groups)
    result["ci_unit"] = "image" if test_groups is None else "inferred block"
    predictions = ROOT / "artifacts" / "predictions" / f"{name}.csv"
    frame = pd.DataFrame(prob, columns=[f"p{k}" for k in range(prob.shape[1])])
    frame.insert(0, "y_true", y_test)
    if test_groups is not None:
        frame.insert(0, "block", test_groups)
    frame.insert(0, "relative_path", index.relative_path.to_numpy()[split["test"]])
    frame.to_csv(predictions, index=False, float_format="%.6f")
    record = {
        "run": name, "protocol": protocol, "model": model_name, "fold": fold,
        "ablation": ablation, "seed": train_cfg["seed"], "test_images": len(y_test),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epochs_run": len(history), "metrics": result, "history": history,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "os": platform.platform(),
        },
    }
    metrics_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"test acc {result['accuracy']:.4f} macro_f1 {result['macro_f1']:.4f}", flush=True)
    return metrics_path


def plan(project: dict) -> list[dict]:
    """Every run behind the tables, in priority order."""
    from .models import MODEL_NAMES

    runs = [{"protocol": "original", "model_name": m} for m in MODEL_NAMES]
    runs += [{"protocol": "augmented", "model_name": m} for m in MODEL_NAMES]
    runs += [{"protocol": "original", "model_name": "camcnn", "ablation": a} for a in ABLATIONS]
    runs += [{"protocol": "original", "model_name": m, "fold": f}
             for f in range(1, project["training"]["folds"])
             for m in ("camcnn", "cnn_attention")]
    return runs


def experiments(_args) -> None:
    project = load_project()
    cache = {}
    for job in plan(project):
        protocol = job["protocol"]
        if protocol not in cache:
            cache = {protocol: load_dataset(project, protocol)}
        run_one(project, data=cache[protocol], **job)


def train(args) -> None:
    run_one(load_project(), args.protocol, args.model, args.fold, args.ablation,
            args.epochs, args.force)


def evaluate(args) -> None:
    """Recompute metrics from a saved prediction file."""
    frame = pd.read_csv(args.predictions)
    prob = frame[[c for c in frame.columns if c.startswith("p") and c[1:].isdigit()]].to_numpy()
    result = metrics_from_probabilities(frame.y_true.to_numpy(), prob)
    print(json.dumps(result, indent=1))


def report(_args) -> None:
    from .plots import make_all

    make_all()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="alzheimers_camcnn", description=__doc__)
    sub = parser.add_subparsers(required=True)
    sub.add_parser("validate", help=validate.__doc__).set_defaults(func=validate)
    t = sub.add_parser("train", help="train and test one model")
    t.add_argument("--model", default="camcnn")
    t.add_argument("--protocol", choices=PROTOCOLS, default="original")
    t.add_argument("--fold", type=int, default=0)
    t.add_argument("--ablation", choices=sorted(ABLATIONS))
    t.add_argument("--epochs", type=int)
    t.add_argument("--force", action="store_true")
    t.set_defaults(func=train)
    sub.add_parser("experiments", help="run every planned model").set_defaults(func=experiments)
    e = sub.add_parser("evaluate", help=evaluate.__doc__)
    e.add_argument("--predictions", required=True)
    e.set_defaults(func=evaluate)
    sub.add_parser("report", help="regenerate tables and figures").set_defaults(func=report)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
