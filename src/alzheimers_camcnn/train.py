"""Training loop with validation-only model selection."""

from __future__ import annotations

import random
import time

import numpy as np
import torch

from .evaluate import metrics_from_probabilities
from .models.losses import total_loss
from .transforms import prepare


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, images: torch.Tensor, indices: np.ndarray, device: str, batch: int = 128):
    model.eval()
    out = []
    for start in range(0, len(indices), batch):
        x = images[indices[start:start + batch]].to(device)
        out.append(torch.softmax(model(prepare(x))["logits"].float(), dim=1).cpu())
    return torch.cat(out).numpy()


def train_model(model, images: torch.Tensor, labels: np.ndarray, split: dict, train_cfg: dict,
                aug_cfg: dict, loss_cfg: dict, device: str = "cpu", epochs: int | None = None,
                checkpoint=None, log=print) -> list[dict]:
    """Train, keep the epoch with best validation macro-F1, restore it. Never reads test."""
    model.to(device)
    y = torch.from_numpy(labels).long()
    train_idx, val_idx = split["train"], split["val"]
    weights = None
    if train_cfg["class_weighted_loss"]:
        counts = np.bincount(labels[train_idx], minlength=4)  # training data only
        weights = torch.tensor(
            len(train_idx) / (4 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    epochs = epochs or train_cfg["epochs"]
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    amp = train_cfg["mixed_precision"] and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_state, stale, history = -1.0, None, 0, []
    size = train_cfg["batch_size"]
    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        order = np.random.permutation(train_idx)
        loss_sum, correct, seen = 0.0, 0, 0
        for start in range(0, len(order), size):
            idx = order[start:start + size]
            if len(idx) < 2:  # batch norm needs two samples
                continue
            x = prepare(images[idx].to(device), aug_cfg)
            target = y[idx].to(device)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=amp):
                output = model(x)
            loss = total_loss(output, target, loss_cfg, weights)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            loss_sum += float(loss.detach()) * len(idx)
            correct += int((output["logits"].argmax(1) == target).sum())
            seen += len(idx)
        scheduler.step()
        prob = predict(model, images, val_idx, device)
        val = metrics_from_probabilities(labels[val_idx], prob)
        val_loss = float(-np.log(prob[np.arange(len(val_idx)), labels[val_idx]] + 1e-12).mean())
        row = {
            "epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
            "val_cross_entropy": val_loss, "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"], "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        log(f"epoch {epoch:02d} loss {row['train_loss']:.4f} val_f1 {val['macro_f1']:.4f} "
            f"val_acc {val['accuracy']:.4f} {row['seconds']}s")
        if val["macro_f1"] > best:
            best, stale = val["macro_f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= train_cfg["early_stopping_patience"]:
                break
    model.load_state_dict(best_state)
    if checkpoint:
        torch.save({"state_dict": best_state, "val_macro_f1": best}, checkpoint)
    return history
