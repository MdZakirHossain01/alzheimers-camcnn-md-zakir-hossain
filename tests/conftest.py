import numpy as np
import pytest
import torch
from PIL import Image

from alzheimers_camcnn.config import load_yaml

CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def class_dirs():
    return CLASSES


@pytest.fixture
def image_root(tmp_path):
    rng = np.random.default_rng(0)
    for k, name in enumerate(CLASSES):
        folder = tmp_path / name
        folder.mkdir()
        for i in range(10):
            pixels = rng.integers(0, 40, (48, 40), dtype=np.uint8)
            pixels[k * 10:k * 10 + 10] += 180
            Image.fromarray(pixels).save(folder / f"{i}.png")
    return tmp_path


@pytest.fixture
def aug_cfg():
    return load_yaml("configs/project.yaml")["augmentation"]


@pytest.fixture
def camcnn_cfg():
    cfg = load_yaml("configs/camcnn.yaml")
    return {**cfg, "stream1_backbone": "resnet34", "embed_channels": 16, "pretrained": False}
