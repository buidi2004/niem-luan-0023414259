"""Symmetric cross-entropy + Dice, weighted by a per-pixel confidence map."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def symmetric_ce_dice(
    logits: torch.Tensor,
    targets: torch.Tensor,
    conf_map: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
    ignore_index: int = 255,
    smoothing: float = 0.05,
    num_classes: int = 8,
) -> torch.Tensor:
    """SCE (CE + reverse CE) with label smoothing, plus multiclass Dice.

    conf_map uses 1.0 for GPS/manual labels, 0.3-0.5 for weak labels, and 0 for ignore.
    """
    valid = targets != ignore_index
    if conf_map is None:
        weight = valid.float()
    else:
        weight = conf_map.float() * valid.float()
    weight = weight.clamp(0.0, 1.0)
    safe_targets = targets.clone()
    safe_targets = torch.where(valid, safe_targets, torch.zeros_like(safe_targets))

    log_prob = F.log_softmax(logits.float(), dim=1)
    n, c, h, w = logits.shape
    y = safe_targets.clamp(0, num_classes - 1)
    one_hot = F.one_hot(y, num_classes=c).permute(0, 3, 1, 2).float()
    smooth = float(smoothing)
    one_hot = one_hot * (1.0 - smooth) + smooth / c
    ce = -(one_hot * log_prob).sum(dim=1)
    # Reverse CE: model distribution against the smoothed label.
    prob = log_prob.exp().clamp(min=1e-6, max=1.0)
    rce = -(prob * one_hot.clamp(min=1e-6).log()).sum(dim=1)
    sce = ce + rce
    denom = weight.sum().clamp(min=1.0)
    sce_loss = (sce * weight).sum() / denom

    dims = (0, 2, 3)
    inter = (prob * one_hot * weight.unsqueeze(1)).sum(dim=dims)
    card = ((prob + one_hot) * weight.unsqueeze(1)).sum(dim=dims)
    dice = 1.0 - (2.0 * inter + 1.0) / (card + 1.0)
    if class_weights is not None:
        cw = class_weights.float()
        cw = cw / cw.mean().clamp(min=1e-6)
        dice = (dice * cw).mean()
    else:
        dice = dice.mean()
    return sce_loss + dice
