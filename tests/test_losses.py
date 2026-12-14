import pytest
import torch

from alzheimers_camcnn.models.losses import (
    cross_network_similarity_loss,
    entropy_loss,
    kl_divergence,
    rank_loss,
    spatial_mask_loss,
    total_loss,
)


def test_mask_loss_is_zero_inside_bounds_and_matches_formula_outside():
    inside = torch.full((2, 1, 4, 4), 0.4)
    assert spatial_mask_loss(inside, 0.25, 0.6).item() == 0
    assert spatial_mask_loss(torch.ones(1, 1, 4, 4), 0.25, 0.6).item() == pytest.approx(0.4)
    assert spatial_mask_loss(torch.zeros(1, 1, 4, 4), 0.25, 0.6).item() == pytest.approx(0.25)


def test_mask_loss_gradient_and_bound_validation():
    mask = torch.full((1, 1, 4, 4), 0.9, requires_grad=True)
    spatial_mask_loss(mask, 0.25, 0.6).backward()
    assert (mask.grad > 0).all()
    with pytest.raises(ValueError):
        spatial_mask_loss(mask, 0.7, 0.6)


def test_kl_and_similarity_modes():
    a = torch.randn(5, 4, requires_grad=True)
    b = torch.randn(5, 4)
    assert kl_divergence(a, a).abs().max() < 1e-6
    literal = cross_network_similarity_loss(a, b, 2.0, "paper_literal")
    assert literal.item() == pytest.approx(2 * kl_divergence(a, b).mean().item())
    assert cross_network_similarity_loss(a, b, 1e6, "hinge").item() == 0
    literal.backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        cross_network_similarity_loss(a, b, 1.0, "other")


def test_rank_loss_rewards_the_second_stream():
    target = torch.tensor([0])
    weak, strong = torch.tensor([[0.0, 0, 0, 0]]), torch.tensor([[9.0, 0, 0, 0]])
    assert rank_loss(weak, strong, target, 0.05).item() == 0
    assert rank_loss(strong, weak, target, 0.05).item() > 0.5


def test_total_loss_uses_each_term(camcnn_cfg):
    output = {"logits": torch.randn(3, 4), "aux1": torch.randn(3, 4),
              "aux2": torch.randn(3, 4), "mask": torch.ones(3, 1, 4, 4)}
    target = torch.tensor([0, 1, 2])
    cfg = {**camcnn_cfg["losses"], "lambda_entropy": 0.5}
    full = total_loss(output, target, cfg).item()
    for key in ("lambda_sm", "lambda_cns", "lambda_rank", "lambda_entropy", "lambda_aux"):
        assert total_loss(output, target, {**cfg, key: 0.0}).item() < full
    assert entropy_loss(torch.zeros(1, 4)).item() == pytest.approx(1.3863, abs=1e-3)
