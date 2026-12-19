"""Per-part distances and sharpness-guided part reliability (SPR)."""

import torch
from torch.nn import functional as F


def distance(x, y, cosine=False):
    """[B, D, P] by [G, D, P] -> [B, G, P], without a [B, G, D, P] buffer."""
    if cosine:
        x, y = F.normalize(x, dim=1), F.normalize(y, dim=1)
    x = x.permute(2, 0, 1).contiguous()
    y = y.permute(2, 0, 1).contiguous()
    dot = torch.bmm(x, y.transpose(1, 2))
    if cosine:
        d = 1. - dot
    else:
        xx = x.square().sum(-1).unsqueeze(2)
        yy = y.square().sum(-1).unsqueeze(1)
        d = (xx + yy - 2. * dot).clamp_min_(0).sqrt_()
    return d.permute(1, 2, 0)


def branches(probe, cal):
    centered = probe - cal.mu_short
    return (distance(cal.transport(probe), cal.full),
            distance(centered, cal.full - cal.mu_full, cosine=True),
            distance(probe, cal.short),
            distance(centered, cal.short - cal.mu_short, cosine=True))


def reliability(dual, same_view=None):
    """Unnormalized weights. Keep masked entries in the index grid, as in the paper."""
    if same_view is not None:
        dual = dual.masked_fill(same_view.unsqueeze(-1), 1e9)
    n = dual.shape[1]
    ordered = dual.sort(dim=1).values
    gap = ordered[:, n // 2] - ordered[:, 0]
    iqr = ordered[:, 3 * n // 4] - ordered[:, n // 4]
    return (gap / iqr.clamp_min(1e-6)).clamp_min(0) + 1e-3
