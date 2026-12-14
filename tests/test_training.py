import numpy as np
import torch

from alzheimers_camcnn.evaluate import (
    bootstrap_ci,
    confusion,
    metrics_from_probabilities,
    per_class,
)
from alzheimers_camcnn.models import build_model
from alzheimers_camcnn.reporting import paper_confusion_audit
from alzheimers_camcnn.train import predict, set_seed, train_model


def test_one_vs_rest_metrics_by_hand():
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    pred = np.array([0, 1, 1, 1, 2, 0, 3, 3])
    rows = per_class(confusion(y, pred))
    assert rows[0]["sensitivity"] == 0.5 and rows[0]["specificity"] == 5 / 6
    assert rows[1]["precision"] == 2 / 3 and rows[1]["sensitivity"] == 1.0
    result = metrics_from_probabilities(y, np.eye(4)[pred])
    assert result["accuracy"] == 0.75 and result["balanced_accuracy"] == 0.75
    perfect = metrics_from_probabilities(y, np.eye(4)[y])
    assert perfect["macro_auc"] == 1.0 and perfect["macro_specificity"] == 1.0
    low, high = bootstrap_ci(y, np.eye(4)[pred], resamples=200)
    assert low <= 0.75 <= high


def test_paper_matrix_does_not_give_the_printed_numbers():
    audit = paper_confusion_audit()
    assert round(audit["accuracy"], 2) == 95.26
    assert round(audit["macro_specificity"], 2) == 98.42


def test_checkpoint_round_trip_and_selection(tmp_path, camcnn_cfg, aug_cfg):
    set_seed(1)
    images = torch.randint(0, 255, (16, 64, 64), dtype=torch.uint8)
    labels = np.tile(np.arange(4), 4)
    split = {"train": np.arange(8), "val": np.arange(8, 12), "test": np.arange(12, 16)}
    train_cfg = {"batch_size": 4, "epochs": 2, "learning_rate": 1e-3, "weight_decay": 0.0,
                 "early_stopping_patience": 5, "mixed_precision": False,
                 "class_weighted_loss": True}
    model = build_model("camcnn", camcnn_cfg, pretrained=False)
    path = tmp_path / "best.pt"
    history = train_model(model, images, labels, split, train_cfg, aug_cfg,
                          camcnn_cfg["losses"], checkpoint=path, log=lambda _: None)
    assert len(history) == 2
    clone = build_model("camcnn", camcnn_cfg, pretrained=False)
    clone.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
    assert np.allclose(predict(model, images, split["test"], "cpu"),
                       predict(clone, images, split["test"], "cpu"))
