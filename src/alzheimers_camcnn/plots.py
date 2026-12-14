"""Tables 5-12 and figures 1-10, generated only from saved artifacts."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import auc, roc_curve

from .cli import camcnn_config, load_dataset, make_split, run_id
from .config import ROOT, load_project
from .models import MODEL_NAMES
from .reporting import PAPER_CONFUSION, PAPER_RESULTS, paper_confusion_audit

LABELS = {"vgg16": "VGG16", "vgg19": "VGG19", "resnet": "ResNet-50",
          "cnn_attention": "CNN+Attention", "camcnn": "CAM-CNN"}
PROTOCOL_LABELS = {"original": "A: originals only", "augmented": "B: augmented, random split"}
METRICS = ROOT / "artifacts" / "metrics"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"


def load_runs() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in METRICS.glob("*.json")}


def kept_checkpoint(run: dict) -> str:
    """Only full CAM-CNN fold-0 weights are saved; say so instead of naming a missing file."""
    path = f"artifacts/checkpoints/{run['run']}.pt"
    return path if (ROOT / path).exists() else "not retained"


def predictions(name: str):
    frame = pd.read_csv(ROOT / "artifacts" / "predictions" / f"{name}.csv")
    return frame, frame.y_true.to_numpy(), frame[["p0", "p1", "p2", "p3"]].to_numpy()


def save(fig, name: str, caption: str, sources: list[str], project: dict) -> None:
    FIGURES.mkdir(exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{suffix}", dpi=project["output"]["dpi"],
                    bbox_inches="tight")
    plt.close(fig)
    sidecar = {
        "caption": caption, "source_runs": sources,
        "dataset": project["dataset"]["source_url"],
        "archive_sha256": project["dataset"]["archive_sha256"],
        "split_seed": project["training"]["seed"],
        "class_order": project["dataset"]["class_names"],
        "checkpoints": [kept_checkpoint({"run": s}) for s in sources],
    }
    (FIGURES / f"{name}.json").write_text(json.dumps(sidecar, indent=1), encoding="utf-8")


def diagram(boxes, arrows, size, title):
    fig, ax = plt.subplots(figsize=size)
    for x, y, w, h, text, colour in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc=colour, ec="#333333"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#333333"})
    ax.set_xlim(min(b[0] for b in boxes) - 0.2, max(b[0] + b[2] for b in boxes) + 0.2)
    ax.set_ylim(min(b[1] for b in boxes) - 0.2, max(b[1] + b[3] for b in boxes) + 0.2)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    return fig


def pipeline_figure(project):
    steps = [
        "Kaggle archive\n(SHA-256 recorded)", "Index, integrity,\nduplicate audit",
        "Split\n(before augmentation)", "Training-only\naugmentation",
        "Train; select on\nvalidation macro-F1", "One test\nevaluation"]
    boxes = [(i * 2.0, 0, 1.6, 0.9, s, "#e8f0fe") for i, s in enumerate(steps)]
    arrows = [((i * 2.0 + 1.65, 0.45), (i * 2.0 + 1.95, 0.45)) for i in range(len(steps) - 1)]
    fig = diagram(boxes, arrows, (12, 2), "Experiment pipeline")
    save(fig, "figure_03_pipeline", "Experiment pipeline implemented here.", [], project)


def architecture_figure(project):
    cfg = camcnn_config()
    blue, green, amber = "#e8f0fe", "#e6f4ea", "#fef7e0"
    boxes = [
        (0, 1.0, 1.3, 0.8, "MRI slice\n128x128", blue),
        (2.0, 2.0, 1.8, 0.8, f"CNN1: {cfg['stream1_backbone']}\nF", green),
        (2.0, 0.0, 1.8, 0.8, f"CNN2: {cfg['stream2_backbone']}\nF'", green),
        (4.5, 2.0, 1.4, 0.8, "1x1 conv\nA", blue), (4.5, 0.0, 1.4, 0.8, "1x1 conv\nA'", blue),
        (6.6, 3.0, 2.2, 0.9, "M = max_c(A)\n1x1 tanh, 1x1 sigmoid\nM_b", amber),
        (6.6, 2.0, 2.2, 0.7, "S = A x M_b, GAP", amber), (6.6, 0.0, 2.2, 0.7, "GAP", blue),
        (9.6, 1.0, 1.4, 0.8, "sum", blue), (11.7, 1.0, 1.6, 0.8, "linear +\nsoftmax (4)", blue),
    ]
    arrows = [((1.35, 1.5), (1.95, 2.3)), ((1.35, 1.3), (1.95, 0.5)), ((3.85, 2.4), (4.45, 2.4)),
              ((3.85, 0.4), (4.45, 0.4)), ((5.95, 2.5), (6.55, 3.4)), ((5.95, 2.35), (6.55, 2.35)),
              ((7.7, 2.95), (7.7, 2.75)), ((5.95, 0.35), (6.55, 0.35)), ((8.85, 2.3), (9.55, 1.6)),
              ((8.85, 0.4), (9.55, 1.2)), ((11.05, 1.4), (11.65, 1.4))]
    fig = diagram(boxes, arrows, (12, 4), "CAM-CNN as implemented")
    save(fig, "figure_04_camcnn_architecture",
         "Implemented architecture. Backbone choices are assumptions.", [], project)


def data_figures(project):
    names = project["dataset"]["class_names"]
    dist = pd.read_csv(TABLES / "table_02_class_distribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (folder, title) in zip(axes, [("original", "OriginalDataset"),
                                          ("augmented", "AugmentedAlzheimerDataset")]):
        values = dist[dist.folder == folder].set_index("class").loc[names, "images"]
        bars = ax.bar(range(4), values, color="#4c72b0")
        ax.bar_label(bars)
        ax.set_xticks(range(4), [n.replace(" Demented", "\nDemented") for n in names], fontsize=8)
        ax.set_title(f"{title} ({values.sum():,})")
        ax.margins(y=0.12)
    save(fig, "figure_01_class_distribution", "Class counts of both folders.", [], project)

    index, images = load_dataset(project, "original")
    fig, axes = plt.subplots(4, 6, figsize=(9, 6.5))
    rng = np.random.default_rng(project["training"]["seed"])
    for k, row in enumerate(axes):
        chosen = rng.choice(np.flatnonzero(index.class_index.to_numpy() == k), 6, replace=False)
        for ax, i in zip(row, chosen):
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(names[k].replace(" Demented", "\nDemented"), fontsize=8)
    save(fig, "figure_02_sample_images",
         "Random original images. Source: Kaggle uraninjo (LGPL-3.0).", [], project)

    import torch

    from .transforms import augment

    torch.manual_seed(project["training"]["seed"])
    sample = torch.from_numpy(images[:6]).unsqueeze(1).float() / 255
    changed = augment(sample, project["augmentation"])
    fig, axes = plt.subplots(2, 6, figsize=(9, 3.4))
    for row, batch, title in zip(axes, (sample, changed), ("before", "after")):
        for ax, image in zip(row, batch):
            ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(title)
    save(fig, "augmentation_preview", "Training-only augmentation.", [], project)


def tables(project, runs):
    cfg = camcnn_config()
    config_rows, hardware = [], []
    for model in MODEL_NAMES:
        run = runs.get(run_id("original", model, 0))
        if not run:
            continue
        backbone = {"vgg16": "vgg16", "vgg19": "vgg19", "resnet": "resnet50",
                    "cnn_attention": "vgg16",
                    "camcnn": f"{cfg['stream1_backbone']}+{cfg['stream2_backbone']}"}[model]
        config_rows.append({
            "model": LABELS[model], "backbone": backbone, "initialisation": "ImageNet1K_V1",
            "frozen_layers": "none", "input": "128x128 grey replicated to 3 channels",
            "parameters": run["parameters"], "trainable": run["trainable_parameters"],
            "checkpoint": kept_checkpoint(run)})
    pd.DataFrame(config_rows).to_csv(TABLES / "table_05_model_configuration.csv", index=False)

    rows = []
    for run in runs.values():
        m = run["metrics"]
        rows.append({
            "protocol": run["protocol"], "model": LABELS[run["model"]], "fold": run["fold"],
            "ablation": run["ablation"] or "", "accuracy": m["accuracy"],
            "accuracy_ci_low": m["accuracy_ci95"][0], "accuracy_ci_high": m["accuracy_ci95"][1],
            "macro_precision": m["macro_precision"], "macro_recall": m["macro_sensitivity"],
            "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
            "micro_f1": m["micro_f1"], "balanced_accuracy": m["balanced_accuracy"],
            "macro_auc": m["macro_auc"], "macro_specificity": m["macro_specificity"],
            "sensitivity_definition": "one-vs-rest, unweighted mean of 4 classes",
            "specificity_definition": "one-vs-rest, unweighted mean of 4 classes",
            "seed": run["seed"], "split": PROTOCOL_LABELS[run["protocol"]],
            "test_images": run["test_images"], "epochs": run["epochs_run"],
            "checkpoint": kept_checkpoint(run)})
    every = pd.DataFrame(rows).sort_values(["protocol", "ablation", "model", "fold"])
    every.to_csv(TABLES / "all_runs.csv", index=False, float_format="%.4f")
    main = every[(every.fold == 0) & (every.ablation == "")]
    main[main.model != "CAM-CNN"].to_csv(
        TABLES / "table_06_baseline_metrics.csv", index=False, float_format="%.4f")
    main[main.model == "CAM-CNN"].to_csv(
        TABLES / "table_07_camcnn_metrics.csv", index=False, float_format="%.4f")

    names = project["dataset"]["class_names"]
    per, matrix_rows = [], []
    for run in runs.values():
        if run["fold"] or run["ablation"]:
            continue
        for row, value in zip(run["metrics"]["per_class"], run["metrics"]["auc_per_class"]):
            per.append({"protocol": run["protocol"], "model": LABELS[run["model"]],
                        "class": names[row["class_index"]], **row, "auc": value})
        for true, counts in enumerate(run["metrics"]["confusion_matrix"]):
            matrix_rows.append({"protocol": run["protocol"], "model": LABELS[run["model"]],
                                "true_class": names[true],
                                **{f"pred_{n}": c for n, c in zip(names, counts)}})
    pd.DataFrame(per).sort_values(["protocol", "model", "class_index"]).to_csv(
        TABLES / "table_08_per_class_metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(matrix_rows).sort_values(["protocol", "model"], kind="stable").to_csv(
        TABLES / "table_09_confusion_matrix.csv", index=False)

    ablation = every[(every.model == "CAM-CNN") & (every.protocol == "original")
                     & (every.fold == 0)].copy()
    ablation["ablation"] = ablation.ablation.replace("", "full model")
    ablation[["ablation", "accuracy", "accuracy_ci_low", "accuracy_ci_high", "macro_f1",
              "macro_auc", "epochs"]].to_csv(
        TABLES / "table_10_ablation_results.csv", index=False, float_format="%.4f")

    comparison = []
    for model in MODEL_NAMES:
        for metric, key in (("accuracy", "accuracy"), ("sensitivity", "macro_sensitivity"),
                            ("specificity", "macro_specificity")):
            row = {"model": LABELS[model], "metric": metric,
                   "paper_percent": PAPER_RESULTS[model][metric]}
            for protocol in ("original", "augmented"):
                run = runs.get(run_id(protocol, model, 0))
                row[f"recomputed_{protocol}_percent"] = (
                    round(100 * run["metrics"][key], 2) if run else "")
            comparison.append(row)
    audit = paper_confusion_audit()
    for metric, key in (("accuracy", "accuracy"), ("sensitivity", "macro_sensitivity"),
                        ("specificity", "macro_specificity")):
        comparison.append({"model": "CAM-CNN: paper's own Fig. 6 matrix", "metric": metric,
                           "paper_percent": PAPER_RESULTS["camcnn"][metric],
                           "implied_by_paper_matrix_percent": round(audit[key], 2)})
    pd.DataFrame(comparison).to_csv(TABLES / "table_11_paper_vs_recomputed_results.csv",
                                    index=False)

    folds = every[(every.protocol == "original") & (every.ablation == "")]
    summary = folds.groupby("model")[["accuracy", "macro_f1", "macro_auc"]].agg(
        ["count", "mean", "std"])
    summary = summary[summary[("accuracy", "count")] > 1]
    if len(summary):
        summary.columns = ["_".join(c) for c in summary.columns]
        summary.to_csv(TABLES / "table_13_kfold_summary.csv", float_format="%.4f")

    for run in runs.values():
        hardware.append(run["environment"])
    frame = pd.DataFrame(hardware).drop_duplicates()
    frame["numpy"] = np.__version__
    frame["pandas"] = pd.__version__
    frame.to_csv(TABLES / "table_12_hardware_software_manifest.csv", index=False)


def result_figures(project, runs):
    names = [n.replace(" Demented", "") for n in project["dataset"]["class_names"]]
    main = {(p, m): runs[run_id(p, m, 0)] for p in PROTOCOL_LABELS for m in MODEL_NAMES
            if run_id(p, m, 0) in runs}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (key, title) in zip(axes, [("accuracy", "Accuracy"), ("macro_f1", "Macro F1")]):
        for offset, protocol in ((-0.2, "original"), (0.2, "augmented")):
            values = [100 * main[protocol, m]["metrics"][key] if (protocol, m) in main else 0
                      for m in MODEL_NAMES]
            bars = ax.bar(np.arange(5) + offset, values, 0.4, label=PROTOCOL_LABELS[protocol])
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
        ax.set_xticks(range(5), [LABELS[m] for m in MODEL_NAMES], fontsize=8)
        ax.set_title(f"{title} (%)")
        ax.set_ylim(0, 110)
    axes[0].legend(fontsize=8, loc="lower left")
    save(fig, "figure_05_baseline_comparison", "Test results under both protocols.",
         [r["run"] for r in main.values()], project)

    full = [run_id(p, "camcnn", 0) for p in PROTOCOL_LABELS if run_id(p, "camcnn", 0) in runs]
    paper_counts = PAPER_CONFUSION
    fig, axes = plt.subplots(1, len(full) + 1, figsize=(4.2 * (len(full) + 1), 3.8))
    panels = [(np.array(runs[n]["metrics"]["confusion_matrix"], dtype=float),
               PROTOCOL_LABELS[runs[n]["protocol"]]) for n in full]
    panels.append((paper_counts, "Paper Fig. 6 (class order unlabelled)"))
    for ax, (matrix, title) in zip(np.atleast_1d(axes), panels):
        share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{share[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.5 else "black")
        ticks = names if "Paper" not in title else list("0123")
        ax.set_xticks(range(4), ticks, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(4), ticks, fontsize=7)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    save(fig, "figure_06_confusion_matrix_camcnn", "Row-normalised confusion matrices.",
         full, project)

    fig, axes = plt.subplots(len(full), 2, figsize=(9, 3.2 * len(full)), squeeze=False)
    for row, name in zip(axes, full):
        history = pd.DataFrame(runs[name]["history"])
        row[0].plot(history.epoch, history.train_loss, label="training total loss")
        row[0].plot(history.epoch, history.val_cross_entropy, label="validation cross-entropy")
        row[1].plot(history.epoch, history.train_accuracy, label="training (augmented)")
        row[1].plot(history.epoch, history.val_accuracy, label="validation")
        for ax in row:
            ax.set_xlabel("epoch")
            ax.legend(fontsize=7)
        row[0].set_title(PROTOCOL_LABELS[runs[name]["protocol"]], fontsize=9)
    fig.tight_layout()
    save(fig, "figure_07_training_validation_curves", "CAM-CNN training history.", full, project)

    fig, axes = plt.subplots(1, len(full), figsize=(4.5 * len(full), 4), squeeze=False)
    for ax, name in zip(axes[0], full):
        _, y, prob = predictions(name)
        for k in range(4):
            fpr, tpr, _ = roc_curve(y == k, prob[:, k])
            ax.plot(fpr, tpr, label=f"{names[k]} AUC {auc(fpr, tpr):.3f}")
        ax.plot([0, 1], [0, 1], "k:", linewidth=1)
        ax.set_title(PROTOCOL_LABELS[runs[name]["protocol"]], fontsize=9)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.legend(fontsize=7, loc="lower right")
    save(fig, "figure_08_roc_curves", "One-vs-rest ROC, CAM-CNN.", full, project)

    ablation = pd.read_csv(TABLES / "table_10_ablation_results.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(ablation))
    accuracy = 100 * ablation.accuracy
    errors = [accuracy - 100 * ablation.accuracy_ci_low,
              100 * ablation.accuracy_ci_high - accuracy]
    ax.errorbar(accuracy, y, xerr=errors, fmt="o", capsize=3)
    ax.set_yticks(y, ablation.ablation)
    ax.set_xlabel("test accuracy (%) with 95 % image-bootstrap interval")
    ax.invert_yaxis()
    save(fig, "figure_10_ablation_study", "CAM-CNN ablations, protocol A, fold 0.",
         [run_id("original", "camcnn", 0)], project)


def attention_figure(project, runs):
    name = run_id("original", "camcnn", 0)
    checkpoint = ROOT / "artifacts" / "checkpoints" / f"{name}.pt"
    if name not in runs or not checkpoint.exists():
        print("figure 9 skipped: checkpoint not available")
        return
    import torch

    from .explain import attention_map, grad_cam
    from .models import build_model
    from .transforms import prepare

    device = "cuda" if torch.cuda.is_available() else "cpu"
    index, images = load_dataset(project, "original")
    split, _ = make_split(project, "original", index, images, 0)
    model = build_model("camcnn", camcnn_config(), pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state)
    model.to(device)
    labels = index.class_index.to_numpy()
    chosen = np.array([split["test"][labels[split["test"]] == k][0] for k in range(4)])
    x = prepare(torch.from_numpy(images[chosen]).to(device))
    masks = attention_map(model, x).cpu()
    cams, prob = grad_cam(model, x, model.features1)
    names = project["dataset"]["class_names"]
    fig, axes = plt.subplots(4, 3, figsize=(7, 9))
    for row, i, mask, cam, p in zip(axes, chosen, masks, cams.cpu(), prob.cpu()):
        for ax, overlay in zip(row, (None, mask[0], cam[0])):
            ax.imshow(images[i], cmap="gray")
            if overlay is not None:
                ax.imshow(overlay, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"true {names[labels[i]]}\npred {names[int(p.argmax())]}\n"
                          f"p = {float(p.max()):.3f}", fontsize=7)
    for ax, title in zip(axes[0], ("image", "attention mask M_b", "Grad-CAM (CNN1)")):
        ax.set_title(title, fontsize=9)
    save(fig, "figure_09_attention_heatmaps",
         "First test image of each class. Qualitative only.", [name], project)


def layer_summary() -> None:
    """Text dump of the CAM-CNN layers with parameter counts."""
    from .models import build_model

    model = build_model("camcnn", camcnn_config(), pretrained=False)
    total = sum(p.numel() for p in model.parameters())
    lines = [f"CAM-CNN, {total:,} parameters", ""]
    lines += [f"{name:12s} {sum(p.numel() for p in child.parameters()):>12,}"
              for name, child in model.named_children()]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "model_layers.txt").write_text(
        "\n".join(lines) + "\n\n" + str(model) + "\n", encoding="utf-8")


def make_all() -> None:
    project = load_project()
    runs = load_runs()
    if not runs:
        raise SystemExit("no finished runs in artifacts/metrics")
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    tables(project, runs)
    data_figures(project)
    pipeline_figure(project)
    architecture_figure(project)
    result_figures(project, runs)
    attention_figure(project, runs)
    layer_summary()
    print(f"report built from {len(runs)} runs")
