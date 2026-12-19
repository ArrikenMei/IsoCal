"""Length-matched prototypes (JMGP) and moment transport (LCT)."""

import math

import torch


def interpolate(full, a2, a8, length, upper):
    if not (0 < length < math.inf and 8 < upper < math.inf):
        raise ValueError('Expected a positive probe length and an upper knot above 8')
    if length <= 8:
        left, right, lo, hi = a2, a8, 2, 8
    else:
        left, right, lo, hi = a8, full, 8, upper
    weight = min(1., max(0., math.log(length / lo) / math.log(hi / lo)))
    return (1 - weight) * left + weight * right


def moments(gallery):
    center = gallery.mean(0, keepdim=True)
    radius = torch.linalg.vector_norm(gallery - center, dim=1, keepdim=True).mean(0, keepdim=True)
    return center, radius.clamp_min(1e-5)


class Calibration:
    def __init__(self, full, a2, a8, length, upper):
        self.full = full
        self.short = interpolate(full, a2, a8, length, upper)
        self.mu_full, full_radius = moments(full)
        self.mu_short, short_radius = moments(self.short)
        self.scale = full_radius / short_radius

    def transport(self, probe):
        return (probe - self.mu_short) * self.scale + self.mu_full
