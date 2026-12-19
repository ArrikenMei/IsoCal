"""Short-clip partitions and metrics for CCPG, Gait3D and SUSTech1K."""

import numpy as np

LENGTHS = (2, 4, 8, 16, 30)
UPPER = {'CCPG': 89, 'Gait3D': 95, 'SUSTech1K': 87}
CCPG = {
    'CL': (['U1_D1', 'U2_D2', 'U3_D3'], ['U0_D0_BG', 'U0_D0']),
    'UP': (['U0_D3'], ['U3_D3']),
    'DN': (['U1_D1'], ['U1_D0']),
    'BG': (['U0_D0'], ['U0_D0_BG']),
}


def partitions(dataset, meta):
    if dataset == 'CCPG':
        for name, (enroll, query) in CCPG.items():
            yield name, np.isin(meta['types'], enroll), np.isin(meta['types'], query)
    elif dataset == 'SUSTech1K':
        gallery = meta['types'] == '00-nm'
        yield 'Overall', gallery, ~gallery
    elif dataset == 'Gait3D':
        probe = meta['is_probe']
        if probe.dtype != np.bool_:
            raise ValueError('Gait3D requires a Boolean is_probe array')
        yield 'Overall', ~probe, probe
    else:
        raise ValueError('Unknown dataset: ' + dataset)


def cross_view_hits(dist, q_ids, g_ids, g_views):
    # Rank separately within each gallery view. Remove the diagonal at aggregation.
    columns = []
    for v in np.unique(g_views):
        keep = g_views == v
        nearest = dist[:, keep].argmin(1)
        columns.append(q_ids == g_ids[keep][nearest])
    return np.stack(columns, axis=1)


def cross_view_rank1(hits, q_views, g_views):
    views = np.unique(g_views)
    if len(views) < 2 or not np.isin(q_views, views).all():
        raise ValueError('Need at least two gallery views and matching probe view labels')
    rows = [hits[q_views == v][:, views != v].mean(0).mean() for v in np.unique(q_views)]
    return round(float(np.mean(rows)) * 100, 2)


def retrieval_hits(dist, q_ids, g_ids):
    matches = g_ids[np.argsort(dist, axis=1)] == q_ids[:, None]
    valid = matches.any(1)
    matches = matches[valid]
    precision = matches.cumsum(1) / np.arange(1, len(g_ids) + 1)
    ap = (precision * matches).sum(1) / matches.sum(1)
    return np.column_stack([matches[:, 0], ap])
