import unittest

import numpy as np
import torch
from torch.nn import functional as F

from isocal import Gallery, METHODS, encode_anchors, probe_window, score
from isocal.calibration import Calibration, interpolate, moments
from isocal.fusion import reliability
from isocal.gallery import uniform_starts


class EnrollmentTests(unittest.TestCase):
    def test_center_and_cycle(self):
        np.testing.assert_array_equal(probe_window(np.arange(9), 4), [2, 3, 4, 5])
        np.testing.assert_array_equal(probe_window(np.arange(2), 5), [0, 1, 0, 1, 0])
        with self.assertRaises(ValueError):
            probe_window(np.array([]), 2)

    def test_uniform_windows(self):
        np.testing.assert_array_equal(uniform_starts(4, 8), [0])
        np.testing.assert_array_equal(uniform_starts(5, 2), [0, 1, 2, 3])
        np.testing.assert_array_equal(uniform_starts(16, 2), np.arange(0, 15, 2))
        seq = np.arange(5, dtype='float32')[:, None, None]
        anchors = encode_anchors(seq, lambda clip: torch.from_numpy(clip).amax(0))
        self.assertEqual([a.item() for a in anchors], [4., 2.5, 4.])

    def test_log_knots(self):
        for length, expected in [(1, 2), (2, 2), (4, 5), (8, 8), (16, 20), (64, 32)]:
            self.assertAlmostEqual(interpolate(32, 2, 8, length, 32), expected)
        with self.assertRaises(ValueError):
            interpolate(32, 2, 8, 8, 8)

    def test_moments_after_interpolation(self):
        full = torch.tensor([0., 0., 6.])[:, None, None]
        self.assertAlmostEqual(moments(full)[1].item(), 8 / 3, places=6)
        cal = Calibration(full, full, full.flip(0), 4, 89)
        torch.testing.assert_close(cal.scale, torch.full_like(cal.scale, 2.))
        torch.testing.assert_close(cal.transport(cal.mu_short), cal.mu_full)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(13)
        self.g = Gallery(*(torch.randn(11, 9, 7, generator=rng) for _ in range(3)))
        self.q = torch.randn(5, 9, 7, generator=rng)
        self.mask = torch.arange(5)[:, None] == torch.arange(11)[None, :] % 5

    def test_spr_discrete_positions_and_mask(self):
        d = torch.tensor([0., 1., 2., 4., 6., 8., 9., 10.])[None, :, None]
        self.assertAlmostEqual(reliability(d).item(), 6 / 7 + .001, places=6)
        mask = torch.arange(8)[None, :] < 2
        # Index 6 is a sentinel: masked entries are retained in the index grid.
        self.assertAlmostEqual(reliability(d, mask).item(), 6 / (1e9 - 6) + .001, places=8)

    def test_direct_reference(self):
        q, g = self.q, self.g.full
        short = (self.g.a2 + self.g.a8) / 2
        sc, gc = short - short.mean(0), g - g.mean(0)
        ratio = gc.norm(dim=1).mean(0) / sc.norm(dim=1).mean(0)
        qc = q - short.mean(0)

        def euclidean(a, b):
            return (a[:, None] - b[None]).norm(dim=2)

        def cosine(a, b):
            return 1 - F.cosine_similarity(a[:, None], b[None], dim=2)

        def norm(x):
            return x / x.mean((1, 2), keepdim=True)

        lct = (norm(euclidean(qc * ratio + g.mean(0), g)) + norm(cosine(qc, gc))) / 2
        jmgp = (norm(euclidean(q, short)) + norm(cosine(qc, sc))) / 2
        dual = (lct + jmgp) / 2
        d = dual.masked_fill(self.mask[..., None], 1e9).sort(1).values
        w = (d[:, 5] - d[:, 0]) / (d[:, 8] - d[:, 2]) + .001
        w = w / (w.sum(1, keepdim=True) + 1e-8)
        expected = [x.mean(2) for x in (euclidean(q, g), cosine(q, g), lct, jmgp, dual)]
        expected.append((dual * w[:, None]).sum(2))
        result = score(q, self.g, 4, 89, same_view=self.mask)
        for method, reference in zip(METHODS, expected):
            torch.testing.assert_close(result[method], reference)

    def test_probe_independence(self):
        single = score(self.q[:1], self.g, 16, 95, same_view=self.mask[:1])
        self.q[1:] *= 1000
        mixed = score(self.q, self.g, 16, 95, same_view=self.mask)
        for method in METHODS:
            torch.testing.assert_close(single[method], mixed[method][:1])

    def test_uneven_blocks(self):
        full = score(self.q, self.g, 30, 87, same_view=self.mask)
        split = score(self.q, self.g, 30, 87, same_view=self.mask, batch_size=2, part_block=3)
        for method in METHODS:
            torch.testing.assert_close(full[method], split[method])

    def test_collapsed_features(self):
        zeros = torch.zeros(3, 4, 5)
        result = score(zeros, Gallery(zeros, zeros, zeros), 2, 89, part_block=2)
        self.assertTrue(all(torch.isfinite(x).all() for x in result.values()))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            score(self.q, self.g, 4, 89, same_view=self.mask.float())
        with self.assertRaises(ValueError):
            score(self.q, self.g, 4, 89, part_block=0)
        with self.assertRaises(ValueError):
            Gallery(self.g.full, self.g.a2, self.g.a8[:3])
