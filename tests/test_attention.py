import torch

from alzheimers_camcnn.models.attention import SpatialConfusionAttention


def test_mask_shape_range_and_application():
    module = SpatialConfusionAttention()
    features = torch.randn(2, 8, 6, 5).relu()
    attended, mask = module(features)
    assert attended.shape == features.shape
    assert mask.shape == (2, 1, 6, 5)
    assert torch.isfinite(mask).all()
    assert 0 <= mask.min() and mask.max() <= 1
    assert torch.allclose(attended, features * mask)


def test_mask_follows_the_channel_maximum():
    features = torch.zeros(1, 3, 2, 2)
    features[0, 2, 0, 0] = 5.0
    _, mask = SpatialConfusionAttention()(features)
    assert mask[0, 0, 0, 0] > mask[0, 0, 1, 1]
