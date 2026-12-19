"""Evaluate a single encoder on CCPG, Gait3D or SUSTech1K."""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import Gallery, METHODS, score
from .protocols import (LENGTHS, UPPER, cross_view_hits, cross_view_rank1,
                        partitions, retrieval_hits)


class Rows:
    """Index only the part block requested, including for memory-mapped features."""

    def __init__(self, array, indices):
        self.array = array
        self.indices = indices
        self.shape = (len(indices), *array.shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        rows, channels, parts = index
        return self.array[self.indices[rows], channels, parts]


def evaluate_split(dataset, meta, anchors, probes, gm, pm, length, upper,
                   query_block=512, **options):
    gi, qi = np.flatnonzero(gm), np.flatnonzero(pm)
    if not len(gi) or not len(qi) or query_block < 1:
        raise ValueError('Expected nonempty gallery, probes and positive query_block')
    gallery = Gallery(*(Rows(a, gi) for a in anchors))
    ids = meta['ids']
    cross_view = dataset != 'Gait3D'
    if cross_view:
        views = meta['views']
    hits = {key: [] for key in METHODS}
    for start in range(0, len(qi), query_block):
        ix = qi[start:start + query_block]
        mask = views[ix, None] == views[None, gi] if cross_view else None
        result = score(Rows(probes, ix), gallery, length, upper, same_view=mask, **options)
        for method, distances in result.items():
            if not np.isfinite(distances.numpy()).all():
                raise ValueError('Non-finite scores; check features and precision')
            args = (distances.numpy(), ids[ix], ids[gi])
            hit = cross_view_hits(*args, views[gi]) if cross_view else retrieval_hits(*args)
            hits[method].append(hit)
    stats = {}
    for method in METHODS:
        values = np.concatenate(hits[method])
        if cross_view:
            stats[method] = {'R1': cross_view_rank1(values, views[qi], views[gi])}
        else:
            if not len(values):
                raise ValueError('No probe identities in the gallery')
            r1, ap = values.mean(0) * 100
            stats[method] = {'R1': round(float(r1), 2), 'mAP': round(float(ap), 2)}
    return stats


def evaluate(dataset, cache, lengths=LENGTHS, upper=None, **options):
    """Use a mapping of NumPy arrays (an NPZ file or a memory-mapped directory)."""
    keys = ('ids', 'is_probe') if dataset == 'Gait3D' else ('ids', 'types', 'views')
    meta = {k: cache[k] for k in keys}
    n = len(meta['ids'])
    if any(x.shape != (n,) for x in meta.values()):
        raise ValueError('Expected aligned metadata vectors')
    if dataset == 'CCPG':
        meta['views'] = np.array([str(v).split('_')[0] for v in meta['views']])
    splits = list(partitions(dataset, meta))
    anchors = [cache[k] for k in ('full_embs', 'win_mean_2', 'win_mean_8')]
    if any(len(x) != n for x in anchors):
        raise ValueError('Gallery arrays must align with metadata')
    upper = UPPER[dataset] if upper is None else upper
    report = {'dataset': dataset, 'upper': upper, 'by_length': {}}
    for length in lengths:
        probes = cache[f'probe_{length}']
        if len(probes) != n:
            raise ValueError('Probe array must align with metadata')
        protocols = {name: evaluate_split(dataset, meta, anchors, probes, gm, pm,
                                          length, upper, **options)
                     for name, gm, pm in splits}
        summary = {m: {k: float(np.mean([p[m][k] for p in protocols.values()]))
                       for k in next(iter(protocols.values()))[m]} for m in METHODS}
        report['by_length'][str(length)] = {'protocols': protocols, 'mean': summary}
    return report


def run_cache(dataset, path, **options):
    path = Path(path)
    if path.is_dir():
        marker = path / 'complete'
        if not marker.is_file():
            raise ValueError('Feature export is incomplete')
        if marker.read_text(encoding='utf-8').strip() != dataset:
            raise ValueError('Cache was exported for a different dataset')
        features = {p.stem: np.load(p, mmap_mode='c', allow_pickle=False)
                    for p in path.glob('*.npy')}
        return evaluate(dataset, features, **options)
    with np.load(path, allow_pickle=False) as features:
        return evaluate(dataset, features, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=UPPER)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--lengths', type=int, nargs='+', choices=LENGTHS, default=LENGTHS)
    parser.add_argument('--upper', type=float, help='Override the fixed paper knot')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--query-block', type=int, default=512)
    parser.add_argument('--part-block', type=int, help='Default: 16 if P >= 128, otherwise all parts')
    args = parser.parse_args()
    output = args.output
    result = run_cache(args.dataset, args.cache, lengths=args.lengths, upper=args.upper,
                       device=args.device, batch_size=args.batch_size,
                       query_block=args.query_block, part_block=args.part_block)
    text = json.dumps(result, indent=2, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + '\n', encoding='utf-8')
    else:
        print(text)


if __name__ == '__main__':
    main()
