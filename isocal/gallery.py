"""Sampling conventions shared by enrollment and evaluation."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch


class FeatureArray(Protocol):
    @property
    def shape(self): ...

    def __getitem__(self, index): ...


@dataclass(frozen=True)
class Gallery:
    """Aligned [sequences, channels, parts] arrays or tensors."""

    full: FeatureArray
    a2: FeatureArray
    a8: FeatureArray

    def __post_init__(self):
        shape = self.full.shape
        if len(shape) != 3 or min(shape) < 1 or self.a2.shape != shape or self.a8.shape != shape:
            raise ValueError('Expected three matching, nonempty [G, D, P] arrays')


def _window(sequence, start, length):
    if not len(sequence) or length < 1:
        raise ValueError('Sequence and window lengths must be positive')
    if start + length <= len(sequence):
        return sequence[start:start + length]
    return sequence[(start + np.arange(length)) % len(sequence)]


def probe_window(sequence, length):
    """Center crop, cycling from frame zero for shorter sequences."""
    return _window(sequence, max(0, (len(sequence) - length) // 2), length)


def uniform_starts(total, length):
    last = max(0, total - length)
    return np.rint(np.linspace(0, last, min(8, last + 1))).astype(int)


@torch.no_grad()
def encode_anchors(sequence, encode):
    """Encode one enrollment sequence; encode(clip) returns a [D, P] tensor."""
    if not len(sequence):
        raise ValueError('Cannot enroll an empty sequence')
    anchors = [encode(sequence).float()]
    for length in (2, 8):
        windows = [encode(_window(sequence, start, length)).float()
                   for start in uniform_starts(len(sequence), length)]
        anchors.append(torch.stack(windows).mean(0))
    return tuple(anchors)
