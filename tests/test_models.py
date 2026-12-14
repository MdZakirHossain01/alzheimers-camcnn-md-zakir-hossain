import pytest
import torch

from alzheimers_camcnn.explain import attention_map, grad_cam
from alzheimers_camcnn.models import MODEL_NAMES, build_model


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_pass_for_every_model(name):
    cfg = {"stream1_backbone": "vgg16", "stream2_backbone": "resnet34", "embed_channels": 256,
           "pretrained": False, "attention": True, "fusion": "sum", "mask_init_bias": 0.0}
    model = build_model(name, cfg, pretrained=False).eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 128, 128))
    assert output["logits"].shape == (2, 4)


@pytest.mark.parametrize("change", [{"fusion": "entropy"}, {"attention": False}])
def test_camcnn_variants(camcnn_cfg, change):
    model = build_model("camcnn", {**camcnn_cfg, **change}, pretrained=False)
    output = model(torch.randn(2, 3, 64, 64))
    assert output["logits"].shape == (2, 4)
    assert (output["mask"] is None) == (change.get("attention") is False)


def test_invalid_names():
    with pytest.raises(ValueError):
        build_model("alexnet", {})


def test_grad_cam_and_attention_maps(camcnn_cfg):
    model = build_model("camcnn", camcnn_cfg, pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    cam, prob = grad_cam(model, x, model.features1)
    assert cam.shape == (2, 1, 64, 64) and 0 <= cam.min() and cam.max() <= 1
    assert torch.allclose(prob.sum(1), torch.ones(2))
    assert attention_map(model, x).shape == (2, 1, 64, 64)
