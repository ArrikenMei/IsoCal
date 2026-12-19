import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from isocal import METHODS
from isocal.evaluation import extract, run
from isocal.evaluation.protocols import cross_view_rank1, partitions, retrieval_hits


class ProtocolTests(unittest.TestCase):
    def test_ccpg_roles(self):
        types = np.array(['U1_D1', 'U2_D2', 'U3_D3', 'U0_D0_BG', 'U0_D0', 'U0_D3', 'U1_D0'])
        roles = {k: (np.flatnonzero(g).tolist(), np.flatnonzero(p).tolist())
                 for k, g, p in partitions('CCPG', {'types': types})}
        self.assertEqual(roles, {'CL': ([0, 1, 2], [3, 4]), 'UP': ([5], [2]),
                                 'DN': ([0], [6]), 'BG': ([4], [3])})

    def test_cross_view_averages_views_not_sequences(self):
        hits = np.array([[False, True], [False, True], [False, True]])
        self.assertEqual(cross_view_rank1(hits, np.array([0, 0, 1]), np.array([0, 1])), 50.)

    def test_gait3d_ap_and_missing_matches(self):
        dist = np.array([[1, 2, 3], [3, 2, 1], [2, 1, 3]])
        hits = retrieval_hits(dist, np.array([0, 1, 2]), np.array([0, 1, 0]))
        np.testing.assert_allclose(hits, [[1, (1 + 2 / 3) / 2], [0, .5]])

    def test_cross_view_pipelines(self):
        for ds, types in [('CCPG', ['U1_D1', 'U3_D3', 'U0_D0_BG', 'U0_D0', 'U0_D3', 'U1_D0']),
                          ('SUSTech1K', ['00-nm', '01-nm'])]:
            ids = np.tile([0, 1], 2 * len(types))
            views = np.tile(['a', 'a', 'b', 'b'], len(types))
            if ds == 'CCPG':
                views = np.char.add(views, np.repeat([f'_{i}' for i in range(len(types))], 4))
            cache = dict(ids=ids, views=views, types=np.repeat(types, 4))
            for key in ('full_embs', 'win_mean_2', 'win_mean_8', 'probe_4'):
                cache[key] = np.eye(2, dtype=np.float32)[ids, :, None]
            report = run.evaluate(ds, cache, lengths=[4], query_block=3)
            for method in METHODS:
                self.assertEqual(report['by_length']['4']['mean'][method]['R1'], 100.)


class Pool(torch.nn.Module):
    def forward(self, x):
        return x.amax(dim=1)


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / 'manifest.csv'
        self.cache = self.root / 'cache'
        with self.manifest.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['id', 'is_probe', 'path'])
            for i in range(6):
                name = f'track-{i}.npy'
                x = np.eye(3, dtype='float32')[i % 3, :, None]
                np.save(self.root / name, np.tile(x, (i + 1, 1, 4)))
                writer.writerow([i % 3, int(i >= 3), name])

    def test_torchscript_to_report(self):
        model, report = self.root / 'model.pt', self.root / 'report.json'
        torch.jit.script(Pool()).save(str(model))
        with patch('sys.argv', ['extract', 'Gait3D', str(self.manifest), str(model), str(self.cache)]):
            extract.main()
        with patch('sys.argv', ['run', 'Gait3D', str(self.cache), '--output', str(report),
                                '--query-block', '2', '--part-block', '3']):
            run.main()
        data = json.loads(report.read_text(encoding='utf-8'))
        self.assertEqual(data['upper'], 95)
        self.assertEqual(set(data['by_length']), {'2', '4', '8', '16', '30'})
        for entry in data['by_length'].values():
            for method in METHODS:
                self.assertEqual(entry['mean'][method], {'R1': 100., 'mAP': 100.})
        with self.assertRaises(ValueError):
            run.run_cache('CCPG', self.cache)
        with self.assertRaises(FileExistsError):
            extract.export_cache('Gait3D', self.manifest, self.cache, None)

    def test_partial_export_is_not_usable(self):
        with self.assertRaises(ValueError):
            extract.export_cache('Gait3D', self.manifest, self.cache, lambda clip: torch.zeros(3))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            run.run_cache('Gait3D', self.cache)
