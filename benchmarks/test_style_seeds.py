"""Tests for the per-seed result loading in style.py (needs matplotlib, as in
docker/Dockerfile.plot):

    python3 -m unittest benchmarks/test_style_seeds.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import style as S  # noqa: E402

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"


class SeedRuns(unittest.TestCase):
    def test_reads_seed_files_in_numeric_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            (d / "seeds").mkdir()
            for s in (10, 2, 1):
                (d / "seeds" / f"heldoutdas_s{s}.json").write_text(json.dumps({"k": s}))
            (d / "seeds" / "heldoutdas_sx.json").write_text("{}")
            (d / "heldoutdas.json").write_text(json.dumps({"k": "single"}))
            runs = S.seed_runs(d, "heldoutdas")
        self.assertEqual([s for s, _ in runs], [1, 2, 10])
        self.assertEqual([r["k"] for _, r in runs], [1, 2, 10])

    def test_falls_back_to_single_file(self):
        runs = S.seed_runs(FIXTURES, "heldoutdas")
        self.assertEqual(len(runs), 1)
        self.assertIn("approaches", runs[0][1])

    def test_missing_gives_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(S.seed_runs(pathlib.Path(tmp), "cnn"), [])


class SeedSpread(unittest.TestCase):
    def test_median_and_range_skip_missing(self):
        med, rng = S.seed_spread([0.9, None, 0.5, "x", 0.7])
        self.assertAlmostEqual(med, 0.7)
        self.assertEqual(rng, (0.5, 0.9))

    def test_empty(self):
        med, rng = S.seed_spread([None])
        self.assertFalse(S.finite(med))
        self.assertIsNone(rng)

    def test_seed_list(self):
        self.assertEqual(S.seed_list([3, 1, 2, 4, 5]), "1-5")
        self.assertEqual(S.seed_list([2, 3]), "2, 3")
        self.assertEqual(S.seed_list([1, 4]), "1, 4")


if __name__ == "__main__":
    unittest.main()
