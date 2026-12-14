"""Tables and the arithmetic check of the paper's own numbers."""

from __future__ import annotations

import numpy as np

from .evaluate import summarise

# Fig. 6 of the paper, as printed (row-normalised). Axis labels in the figure are 0-3 only.
PAPER_CONFUSION = np.array([
    [0.98125, 0.0, 0.0104167, 0.00833333],
    [0.0, 1.0, 0.0, 0.0],
    [0.0145833, 0.0, 0.895833, 0.0895833],
    [0.01875, 0.0, 0.0479167, 0.933333],
])
PAPER_RESULTS = {  # section V, percent
    "vgg16": {"sensitivity": 90.57, "specificity": 90.99, "accuracy": 90.86},
    "vgg19": {"sensitivity": 91.32, "specificity": 91.75, "accuracy": 91.54},
    "resnet": {"sensitivity": 93.01, "specificity": 93.27, "accuracy": 93.11},
    "cnn_attention": {"sensitivity": 93.25, "specificity": 93.94, "accuracy": 93.73},
    "camcnn": {"sensitivity": 95.86, "specificity": 95.12, "accuracy": 95.04},
}


def paper_confusion_audit(per_class_count: int = 480) -> dict:
    """What the printed confusion matrix implies, assuming balanced rows of equal size.

    Every printed cell is k/480 to the printed precision, which is why 480 is used.
    """
    counts = PAPER_CONFUSION * per_class_count
    if not np.allclose(counts, np.round(counts), atol=1e-3):
        raise ValueError(f"matrix is not consistent with {per_class_count} images per class")
    summary = summarise(np.round(counts).astype(int))
    return {
        "per_class_test_images": per_class_count,
        "accuracy": 100 * summary["accuracy"],
        "macro_sensitivity": 100 * summary["macro_sensitivity"],
        "macro_specificity": 100 * summary["macro_specificity"],
    }
