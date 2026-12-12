"""Tests for the recording-group bootstrap in style.py (needs numpy + matplotlib,
as in docker/Dockerfile.plot):

    python3 -m unittest benchmarks/test_style_bootstrap.py
"""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import style as S  # noqa: E402


def _size(s, y):
    return np.array([len(s), int((y == 1).sum())])


class ScoreArrays(unittest.TestCase):
    def test_reads_groups_when_every_clip_has_one(self):
        s, y, g = S.score_arrays([{"s": 0.9, "y": 1, "g": 0}, {"s": 0.1, "y": 0, "g": 1}])
        self.assertEqual(list(y), [1, 0])
        self.assertEqual(list(g), [0, 1])

    def test_missing_group_falls_back_to_none(self):
        _, _, g = S.score_arrays([{"s": 0.9, "y": 1, "g": 0}, {"s": 0.1, "y": 0}])
        self.assertIsNone(g)


class GroupBootstrap(unittest.TestCase):
    # Two drone recordings (3 + 1 clips) and two drone-free ones (2 + 2 clips).
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1, 0.3, 0.4])
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    g = np.array([0, 0, 0, 1, 2, 2, 3, 3])

    def test_resamples_whole_groups_within_class(self):
        sizes = S.group_bootstrap(self.s, self.y, self.g, _size, n_boot=300, seed=3)
        # Positive count is a sum of two draws from {3, 1}; negatives always 4.
        self.assertTrue(set(sizes[:, 1]) <= {2, 4, 6})
        self.assertEqual(set(sizes[:, 1]), {2, 4, 6})
        self.assertTrue(np.all(sizes[:, 0] - sizes[:, 1] == 4))

    def test_clip_level_without_groups(self):
        sizes = S.group_bootstrap(self.s, self.y, None, _size, n_boot=50, seed=3)
        self.assertTrue(np.all(sizes == [8, 4]))

    def test_deterministic_for_a_seed(self):
        a = S.group_bootstrap(self.s, self.y, self.g, S.roc_auc_from_scores, 40, seed=5)
        b = S.group_bootstrap(self.s, self.y, self.g, S.roc_auc_from_scores, 40, seed=5)
        np.testing.assert_array_equal(a, b)

    def test_grouped_auc_interval_is_wider_for_correlated_clips(self):
        rng = np.random.default_rng(0)
        # 20 recordings per class, 25 near-identical clips each: the clip-level
        # bootstrap treats 500 clips as independent and comes out too narrow.
        rec_shift = rng.normal(0, 1.0, 40)
        g = np.repeat(np.arange(40), 25)
        y = (g < 20).astype(int)
        s = 0.6 * y + rec_shift[g] + rng.normal(0, 0.05, len(g))
        rows = [{"s": float(a), "y": int(b), "g": int(c)} for a, b, c in zip(s, y, g)]
        lo_g, hi_g = S.bootstrap_auc_ci(rows, n_boot=200, seed=1)
        lo_c, hi_c = S.bootstrap_auc_ci([{"s": r["s"], "y": r["y"]} for r in rows],
                                        n_boot=200, seed=1)
        self.assertGreater(hi_g - lo_g, 2 * (hi_c - lo_c))


if __name__ == "__main__":
    unittest.main()
