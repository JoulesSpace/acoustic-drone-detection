"""Tests for the README result blocks (scripts/readme_tables.py), in particular
the aggregation over training seeds and the single-seed fallback.

Stdlib only:
    python3 -m unittest scripts/test_readme_tables.py
"""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import readme_tables as rt  # noqa: E402

README = "intro\n<!-- headline:start -->\nold\n<!-- headline:end -->\n" \
         "mid\n<!-- results:start -->\nold\n<!-- results:end -->\nend\n"


def heldout(seed: int, commit: str, aucs: dict, rec_cal: float = 0.5) -> dict:
    return {
        "n_test_pos": 10, "n_test_neg": 10, "n_test_recordings": 4,
        "approaches": [
            {"approach": name, "roc_auc": auc,
             "ci": {"unit": "recording", "roc_auc": {"lo": auc - 0.05, "hi": auc + 0.01}},
             "recall_fixed": 0.4, "fpr_fixed": 0.0,
             "recall_calibrated": rec_cal, "fpr_calibrated": 0.05, "mean_infer_ms": 1.0}
            for name, auc in aucs.items()],
        "run_meta": {"seed": seed, "git_commit": commit + "0" * 33},
    }


def cnn(seed: int, auc: float, rec: float, commit: str = "aaaaaaa") -> dict:
    return {"in_distribution": {"roc_auc": 0.99},
            "heldoutdas": {"roc_auc": auc, "recall_fixed": rec, "fpr_fixed": 0.0,
                           "recall_calibrated": 0.0, "fpr_calibrated": 0.0},
            "run_meta": {"seed": seed, "git_commit": commit + "0" * 33}}


class Seeds(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel: str, doc: dict) -> None:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc), encoding="utf-8")

    def multi(self):
        aucs = {1: (0.80, 0.90), 2: (0.95, 0.895), 3: (0.70, 0.905)}
        for s, (a, b) in aucs.items():
            commit = "aaaaaaa" if s == 1 else "bbbbbbb"
            self.write(f"seeds/heldoutdas_s{s}.json",
                       heldout(s, commit, {"jumpy": a, "steady": b}, rec_cal=0.1 * s))
            self.write(f"seeds/cnn_s{s}.json", cnn(s, (0.3, 1.0, 0.6)[s - 1], 0.01 * s, commit))
        return rt.collect(self.dir)

    def test_median_and_range_over_seeds(self):
        rows = self.multi()["rows"]
        self.assertAlmostEqual(rows["jumpy"]["das"], 0.80)
        self.assertEqual(rows["jumpy"]["das_range"], (0.70, 0.95))
        self.assertAlmostEqual(rows["jumpy"]["rec_cal"], 0.2)

    def test_table_ranks_by_median_and_states_seeds(self):
        data = self.multi()
        text = rt.table(data)
        lines = [ln for ln in text.splitlines() if ln.startswith("| `")]
        self.assertIn("`steady`", lines[0])  # median 0.90 beats 0.80
        self.assertIn("0.800 [0.700-0.950]", text)
        self.assertIn("median [range over seeds]", text)
        self.assertIn("3 training seeds (1-3)", text)
        self.assertIn("`aaaaaaa` (seed 1) and `bbbbbbb` (seeds 2, 3)", text)
        self.assertIn("mel-CNN (upstream baseline) | 0.990 | 0.600 [0.300-1.000]", text)

    def test_headline_reports_seed_spread(self):
        text = rt.headline(self.multi())
        self.assertIn("best median ranker is `steady`", text)
        self.assertIn("1 of 2 detectors move", text)
        self.assertIn("up to 0.25 (`jumpy`", text)
        self.assertIn("swings with the training seed", text)
        self.assertIn("catches almost no held-out drone clips", text)

    def test_single_file_falls_back_to_bootstrap_ci(self):
        self.write("heldoutdas.json", heldout(1, "ccccccc", {"steady": 0.9}))
        data = rt.collect(self.dir)
        self.assertEqual(data["seeds"], [1])
        text = rt.table(data)
        self.assertIn("[95% CI]", text)
        self.assertIn("0.900 [0.85-0.91]", text)
        self.assertIn("1 seed", text)
        self.assertIn("1 seed", rt.headline(data))
        self.assertNotIn("Training seed moves", rt.headline(data))

    def test_check_mode(self):
        self.multi()
        readme = self.dir / "README.md"
        readme.write_text(README, encoding="utf-8")
        argv = sys.argv
        try:
            sys.argv = ["x", "--results", str(self.dir), "--readme", str(readme), "--check"]
            self.assertEqual(rt.main(), 1)
            sys.argv = sys.argv[:-1]
            self.assertEqual(rt.main(), 0)
            sys.argv.append("--check")
            self.assertEqual(rt.main(), 0)
        finally:
            sys.argv = argv


if __name__ == "__main__":
    unittest.main()
