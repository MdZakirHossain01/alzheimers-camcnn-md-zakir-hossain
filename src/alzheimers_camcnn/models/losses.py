"""Auxiliary losses. See reports/reproducibility_notes.md for the interpretations."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def spatial_mask_loss(mask: torch.Tensor, b_low: float, b_high: float) -> torch.Tensor:
    """L_sm = (max(b_low*HW - T, 0) + max(T - b_high*HW, 0)) / HW, averaged over the batch."""
    if not 0.0 <= b_low <= b_high <= 1.0:
        raise ValueError("require 0 <= b_low <= b_high <= 1")
    area = mask.shape[-1] * mask.shape[-2]
    total = mask.flatten(1).sum(dim=1)
    return ((F.relu(b_low * area - total) + F.relu(total - b_high * area)) / area).mean()


def kl_divergence(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Per-sample KL(p || q) from logits."""
    log_p = F.log_softmax(logits_p.float(), dim=1)
    log_q = F.log_softmax(logits_q.float(), dim=1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=1)


def cross_network_similarity_loss(logits_a, logits_b, margin: float, mode: str = "paper_literal"):
    """'paper_literal': margin * KL (as printed). 'hinge': max(KL - margin, 0)."""
    divergence = kl_divergence(logits_a, logits_b)
    if mode == "paper_literal":
        return (margin * divergence).mean()
    if mode == "hinge":
        return F.relu(divergence - margin).mean()
    raise ValueError(f"unknown cns_mode {mode!r}")


def rank_loss(logits_a, logits_b, target: torch.Tensor, margin: float) -> torch.Tensor:
    """max(margin - y'_t + y_t, 0): stream b should beat stream a on the true class."""
    index = target[:, None]
    p_a = torch.softmax(logits_a.float(), dim=1).gather(1, index)
    p_b = torch.softmax(logits_b.float(), dim=1).gather(1, index)
    return F.relu(margin - p_b + p_a).mean()


def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(logits.float(), dim=1)
    return -(log_p.exp() * log_p).sum(dim=1).mean()


def total_loss(output: dict, target: torch.Tensor, cfg: dict, class_weights=None):
    """Cross-entropy plus whichever auxiliary terms the model output supports."""
    def ce(logits):
        return F.cross_entropy(logits.float(), target, weight=class_weights)

    loss = ce(output["logits"])
    if "aux1" not in output:  # baselines: classification loss only
        return loss
    loss = loss + cfg["lambda_aux"] * (ce(output["aux1"]) + ce(output["aux2"]))
    if output["mask"] is not None and cfg["lambda_sm"]:
        loss = loss + cfg["lambda_sm"] * spatial_mask_loss(
            output["mask"].float(), cfg["b_low"], cfg["b_high"])
    if cfg["lambda_cns"]:
        loss = loss + cfg["lambda_cns"] * cross_network_similarity_loss(
            output["aux1"], output["aux2"], cfg["cns_margin"], cfg["cns_mode"])
    if cfg["lambda_rank"]:
        loss = loss + cfg["lambda_rank"] * rank_loss(
            output["aux1"], output["aux2"], target, cfg["rank_margin"])
    if cfg["lambda_entropy"]:
        loss = loss + cfg["lambda_entropy"] * entropy_loss(output["logits"])
    return loss
