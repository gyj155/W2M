"""Segmentation losses with balanced weighting of mixed and pure grid cells."""

import torch
from torch.nn import functional as F


def mask_losses(logits, gt):
    if gt.ndim == 2:
        gt = gt[None]
    assert logits.ndim == 3 and logits.shape[0] == gt.shape[0]
    n, h, w = gt.shape
    assert ((gt == 0) | (gt == 1) | (gt == 255)).all()
    valid = gt != 255
    assert valid.flatten(1).any(1).all(), "All-ignore GT cannot be a training target"
    pred = F.interpolate(
        logits.float()[:, None], size=(h, w), mode="bilinear", align_corners=False
    )[:, 0]
    y = (
        ((torch.arange(h, device=gt.device, dtype=torch.float64) + 0.5) * 16 / h)
        .long()
        .clamp_max(15)
    )
    x = (
        ((torch.arange(w, device=gt.device, dtype=torch.float64) + 0.5) * 16 / w)
        .long()
        .clamp_max(15)
    )
    ids = (y[:, None] * 16 + x[None, :]).flatten()[None].expand(n, -1)
    fg = torch.zeros(n, 256, device=gt.device).scatter_add_(
        1, ids, (gt == 1).float().flatten(1)
    )
    bg = torch.zeros_like(fg).scatter_add_(1, ids, (gt == 0).float().flatten(1))
    mixed = ((fg > 0) & (bg > 0)).gather(1, ids).reshape(n, h, w)
    target = (gt == 1).float()
    element = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    means, present = [], []
    for group in (mixed, ~mixed):
        use = valid & group
        count = use.sum((1, 2))
        means.append((element * use).sum((1, 2)) / count.clamp_min(1))
        present.append(count > 0)
    present = torch.stack(present, 1)
    bce = (torch.stack(means, 1) * present).sum(1) / present.sum(1)
    prob = pred.sigmoid()
    dice = 1 - (2 * (prob * target * valid).sum((1, 2)) + 1e-6) / (
        (prob * valid).sum((1, 2)) + (target * valid).sum((1, 2)) + 1e-6
    )
    return bce, dice


def axis_area(x, size, axis):
    # Integrate piecewise-constant original pixels at fractional bin edges.
    x = x.movedim(axis, -1)
    n = x.shape[-1]
    edge = torch.arange(size + 1, device=x.device, dtype=torch.float64) * (n / size)
    lo = edge.floor().long().clamp_max(n)
    fraction = (edge - lo).to(x.dtype)
    integral = F.pad(x.cumsum(-1), (1, 0))
    at = (
        integral.index_select(-1, lo)
        + x.index_select(-1, lo.clamp_max(n - 1)) * fraction
    )
    return ((at[..., 1:] - at[..., :-1]) / (n / size)).movedim(-1, axis)


def area_targets(gt, size):
    assert ((gt == 0) | (gt == 1) | (gt == 255)).all()
    fields = torch.stack((gt.eq(1), gt.ne(255)), 1).float()
    reduced = axis_area(axis_area(fields, size, -2), size, -1)
    mass, valid = reduced[:, 0], reduced[:, 1]
    valid = valid.clamp(0, 1)
    mass = mass.clamp_min(0).minimum(valid)
    return mass / valid.clamp_min(1e-12), valid


def weighted_bce(logits, target, weight):
    element = F.binary_cross_entropy_with_logits(
        logits.float(), target, reduction="none"
    )
    return (element * weight).flatten(1).sum(1) / weight.flatten(1).sum(1).clamp_min(
        1e-12
    )


def auxiliary(coarse, final, gt):
    t16, w16 = area_targets(gt, 16)
    t32, w32 = area_targets(gt, 32)
    return weighted_bce(coarse, t16, w16), weighted_bce(final, t32, w32)


def segmentation_losses(logits, gt, weights):
    """Combine pixel BCE, Dice and auxiliary 32×32 BCE losses."""
    assert weights == dict(ce=0, bce=2, dice=0.5, aux16=0, aux32=0.5)
    bce, dice = mask_losses(logits, gt)
    t32, w32 = area_targets(gt, 32)
    aux32 = weighted_bce(logits, t32, w32)
    losses = dict(
        ce=logits.new_zeros(()),
        bce=bce.mean(),
        dice=dice.mean(),
        aux16=logits.new_zeros(()),
        aux32=aux32.mean(),
    )
    total = 2 * losses["bce"] + 0.5 * losses["dice"] + 0.5 * losses["aux32"]
    return total, losses
