import json

import numpy as np
import pytest

from alzheimers_camcnn import cli, plots
from alzheimers_camcnn.config import load_project


@pytest.fixture
def tiny_project(tmp_path, image_root, class_dirs, monkeypatch):
    """A whole run on synthetic images, writing into a temporary repository root."""
    project = load_project()
    root = tmp_path / "repo"
    for sub in ("artifacts/manifests", "artifacts/metrics", "artifacts/predictions",
                "artifacts/checkpoints", "tables", "figures"):
        (root / sub).mkdir(parents=True)
    for folder in ("OriginalDataset", "AugmentedAlzheimerDataset"):
        target = root / "data" / folder
        for name in class_dirs:
            (target / name).mkdir(parents=True)
            for source in (image_root / name).iterdir():
                (target / name / source.name).write_bytes(source.read_bytes())
    project["dataset"] = {**project["dataset"], "root": str(root / "data"),
                          "image_size": [64, 64]}
    project["training"] = {**project["training"], "epochs": 1, "augmented_protocol_epochs": 1,
                           "batch_size": 8, "mixed_precision": False}
    project["evaluation"] = {**project["evaluation"], "bootstrap_resamples": 20,
                             "near_duplicate_correlation": 0.99999}
    project["output"] = {"dpi": 60}
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "load_project", lambda: project)
    for name, value in (("ROOT", root), ("METRICS", root / "artifacts/metrics"),
                        ("FIGURES", root / "figures"), ("TABLES", root / "tables")):
        monkeypatch.setattr(plots, name, value)
    monkeypatch.setattr(plots, "load_project", lambda: project)
    import alzheimers_camcnn.models as models

    real = models.build_model
    monkeypatch.setattr(models, "build_model",
                        lambda name, cfg, pretrained=True: real(name, {**cfg, "pretrained": False},
                                                                pretrained=False))
    return project, root


def test_validate_train_evaluate_report(tiny_project, capsys):
    project, root = tiny_project
    cli.main(["validate"])
    for protocol in cli.PROTOCOLS:
        cli.main(["train", "--protocol", protocol, "--model", "camcnn"])
    record = json.loads((root / "artifacts/metrics/original__camcnn__fold0.json").read_text())
    assert 0 <= record["metrics"]["accuracy"] <= 1
    capsys.readouterr()
    cli.main(["evaluate", "--predictions",
              str(root / "artifacts/predictions/original__camcnn__fold0.csv")])
    again = json.loads(capsys.readouterr().out)
    assert np.isclose(again["accuracy"], record["metrics"]["accuracy"])
    cli.main(["report"])
    for stem in ("figure_06_confusion_matrix_camcnn", "figure_09_attention_heatmaps"):
        assert (root / "figures" / f"{stem}.png").exists()
        assert (root / "figures" / f"{stem}.json").exists()
    assert (root / "tables/table_11_paper_vs_recomputed_results.csv").exists()


def test_ablation_config_changes_only_its_switch():
    base, changed = cli.camcnn_config(), cli.camcnn_config("no_rank_loss")
    assert changed["losses"]["lambda_rank"] == 0 and base["losses"]["lambda_rank"] > 0
    assert changed["losses"]["lambda_sm"] == base["losses"]["lambda_sm"]
    assert cli.camcnn_config("entropy_fusion")["fusion"] == "entropy"
