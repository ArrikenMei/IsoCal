"""Six matchers evaluated on the same frozen features."""

import torch

from .calibration import Calibration
from .fusion import branches, distance, reliability
from .gallery import Gallery

METHODS = ('euclidean', 'cosine', 'lct', 'jmgp', 'dual', 'isocal')


def _slices(size, step):
    for start in range(0, size, step):
        yield slice(start, min(size, start + step))


def _block_scores(probe, cal, raw, same_view, means):
    split = means is not None
    if means is None:
        means = [x.mean((1, 2), keepdim=True).clamp_min(1e-6) for x in raw]
    for d, scale in zip(raw, means):
        d.div_(scale)
    lct = 0.5 * (raw[0] + raw[1])
    jmgp = 0.5 * (raw[2] + raw[3])
    dual = 0.5 * (lct + jmgp)
    w = reliability(dual, same_view)
    total = w.sum(1, keepdim=True)
    if not split:
        w = w / (total + 1e-8)
    return {
        'euclidean': distance(probe, cal.full).sum(2),
        'cosine': distance(probe, cal.full, cosine=True).sum(2),
        'lct': lct.sum(2), 'jmgp': jmgp.sum(2), 'dual': dual.sum(2),
        'isocal': (dual * w.unsqueeze(1)).sum(2),
    }, total


@torch.no_grad()
def score(probes, gallery: Gallery, length, upper, *, same_view=None, device='cpu',
          batch_size=64, part_block=None):
    """Return six CPU [Q, G] distance tensors (lower is better).

    Use one probe length per call. A Boolean [Q, G] mask excludes same-view
    candidates from SPR only; the evaluation protocol handles final ranking.
    Set part_block to trade an extra pass for a smaller device working set.
    By default, embeddings with at least 128 parts use blocks of 16 parts.
    """
    ng, channels, parts = gallery.full.shape
    if len(probes.shape) != 3 or probes.shape[1:] != (channels, parts) or not len(probes):
        raise ValueError('Expected nonempty probes [Q, D, P] compatible with the gallery')
    nq = len(probes)
    if same_view is not None:
        same_view = torch.as_tensor(same_view)
        if same_view.dtype != torch.bool or same_view.shape != (nq, ng):
            raise ValueError('same_view must be a Boolean [Q, G] matrix')
    block = (16 if parts >= 128 else parts) if part_block is None else part_block
    if batch_size < 1 or block < 1:
        raise ValueError('Batch and block sizes must be positive')

    def to_device(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32).contiguous()

    def blocks():
        for ps in _slices(parts, block):
            anchors = (to_device(a[:, :, ps]) for a in (gallery.full, gallery.a2, gallery.a8))
            cal = Calibration(*anchors, length, upper)
            for qs in _slices(nq, batch_size):
                probe = to_device(probes[qs, :, ps])
                yield qs, probe, cal, branches(probe, cal)
            del cal, probe

    # A part block is not an independent probe: all blocks share each branch scale.
    scales = None
    if block < parts:
        sums = torch.zeros(4, nq, 1, 1, dtype=torch.float64, device=device)
        for qs, probe, cal, raw in blocks():
            for i in range(4):
                sums[i, qs] += raw[i].sum((1, 2), keepdim=True, dtype=torch.float64)
            del raw, probe, cal
        scales = (sums / (ng * parts)).clamp_min_(1e-6).float()

    out = {key: torch.zeros(nq, ng) for key in METHODS}
    weight = torch.zeros(nq, 1)
    for qs, probe, cal, raw in blocks():
        mask = None if same_view is None else same_view[qs].to(device)
        means = None if scales is None else scales[:, qs]
        values, total = _block_scores(probe, cal, raw, mask, means)
        for key, value in values.items():
            out[key][qs] += value.cpu()
        if scales is not None:
            weight[qs] += total.cpu()
        del raw, probe, cal, values
    for key in METHODS[:-1]:
        out[key] /= parts
    if scales is not None:
        out['isocal'] /= weight + 1e-8
    return out
