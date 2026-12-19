"""Build aligned feature arrays from local NPY sequences and a frozen encoder."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .. import encode_anchors, probe_window
from .protocols import LENGTHS, UPPER, partitions


def _metadata(dataset, manifest):
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    fields = ('id', 'path', 'is_probe') if dataset == 'Gait3D' else ('id', 'path', 'type', 'view')
    if not rows or not all((r.get(k) or '').strip() for r in rows for k in fields):
        raise ValueError('Expected nonempty CSV columns: ' + ', '.join(fields))

    def column(key):
        return np.array([r[key].strip() for r in rows])

    meta = {'ids': column('id')}
    if dataset == 'Gait3D':
        flags = column('is_probe')
        if not np.isin(flags, ['0', '1']).all():
            raise ValueError('is_probe must be 0 (gallery) or 1 (probe)')
        meta['is_probe'] = flags == '1'
    else:
        meta.update(types=column('type'), views=column('view'))
    return meta, [manifest.parent / r['path'].strip() for r in rows]


@torch.inference_mode()
def export_cache(dataset, manifest, output, encode, lengths=LENGTHS):
    """encode takes a time-first NumPy clip and returns one [D, P] torch tensor."""
    meta, paths = _metadata(dataset, Path(manifest))
    splits = list(partitions(dataset, meta))
    for name, gm, pm in splits:
        if not gm.any() or not pm.any():
            raise ValueError(f'Missing gallery or probe rows for {name}')
    enroll = np.logical_or.reduce([gm for _, gm, _ in splits])
    query = np.logical_or.reduce([pm for _, _, pm in splits])
    if not lengths or not set(lengths).issubset(LENGTHS):
        raise ValueError(f'Expected a subset of {LENGTHS}')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    meta['seq_lens'] = np.zeros(len(paths), dtype=np.int64)
    arrays = {}
    shape = None
    for i, path in enumerate(paths):
        sequence = np.load(path, allow_pickle=False)
        if not isinstance(sequence, np.ndarray) or not sequence.ndim or not len(sequence):
            raise ValueError(f'Expected a nonempty .npy sequence at row {i + 1}')
        meta['seq_lens'][i] = len(sequence)
        values = {}
        if enroll[i]:
            values['full_embs'], values['win_mean_2'], values['win_mean_8'] = encode_anchors(
                sequence, encode)
        if query[i]:
            for length in lengths:
                values[f'probe_{length}'] = encode(probe_window(sequence, length))
        for key, tensor in values.items():
            if tensor.ndim != 2 or min(tensor.shape) < 1:
                raise ValueError('Encoder must return a nonempty [D, P] tensor')
            if shape is None:
                shape = tuple(tensor.shape)
            if tensor.shape != shape:
                raise ValueError('Encoder output shape changed between clips')
            if key not in arrays:
                dtype = np.float16 if shape[1] >= 128 else np.float32
                arrays[key] = np.lib.format.open_memmap(
                    output / f'{key}.npy', 'w+', dtype=dtype, shape=(len(paths), *shape))
                arrays[key][:] = 0
            data = tensor.float().cpu().numpy().astype(arrays[key].dtype, copy=False)
            if not np.isfinite(data).all():
                raise ValueError(f'Non-finite {key} at row {i + 1}')
            arrays[key][i] = data
    for array in arrays.values():
        array.flush()
    for key, vector in meta.items():
        np.save(output / f'{key}.npy', vector, allow_pickle=False)
    (output / 'complete').write_text(dataset + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=UPPER)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('encoder', type=Path, help='Trusted TorchScript model: [1,T,...] -> [1,D,P]')
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--lengths', type=int, nargs='+', choices=LENGTHS, default=LENGTHS)
    args = parser.parse_args()
    model = torch.jit.load(str(args.encoder), map_location=args.device).eval()

    def encode(clip):
        batch = torch.as_tensor(clip, device=args.device).unsqueeze(0)
        return model(batch).squeeze(0)

    export_cache(args.dataset, args.manifest, args.output, encode, args.lengths)


if __name__ == '__main__':
    main()
