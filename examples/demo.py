"""Run enrollment and retrieval using only synthetic feature sequences."""

import argparse

import numpy as np
import torch

from isocal import Gallery, encode_anchors, probe_window, score


def encode(clip):
    return torch.from_numpy(clip).amax(dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    centers = rng.normal(size=(12, 32, 6))
    tracks = [rng.normal(c, 0.6, size=(40, *c.shape)).astype('float32') for c in centers]
    anchors = [encode_anchors(track, encode) for track in tracks]
    gallery = Gallery(*(torch.stack(group) for group in zip(*anchors)))

    expected = [7, 3, 10]
    clips = [rng.normal(centers[i], 0.6, size=(12, 32, 6)).astype('float32') for i in expected]
    probes = torch.stack([encode(probe_window(clip, 4)) for clip in clips])
    result = score(probes, gallery, length=4, upper=40, device=args.device)
    print('Synthetic example; target gallery indices:', expected)
    for name, distances in result.items():
        print(f'{name:>10}: {distances.argmin(1).tolist()}')


if __name__ == '__main__':
    main()
