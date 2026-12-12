"""Guards the DADS subset sampler against source-block bias.

The DADS stream is ordered by label and source block, so a sampler that keeps
only the head of each class silently trains on one source. These tests fail if
the default sampler stops covering the whole class or stops being deterministic.

Stdlib only (download_dads.py imports its heavy deps lazily):
    python3 -m unittest scripts/test_download_dads.py
"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import download_dads as dd  # noqa: E402

# Real DADS class sizes (no-drone, drone) plus a few awkward ones.
SIZES = [16_729, 163_591, 1_000, 1_001, 2_500]


class SelectIndicesTest(unittest.TestCase):
    def test_spread_covers_most_of_each_class(self):
        for n in SIZES:
            for seed in (0, 1, 7, 12345):
                pos = dd.select_indices(n, 1000, seed)
                cov = dd.coverage(pos, n)
                self.assertGreaterEqual(
                    cov["span"], dd.MIN_SPAN, f"n={n} seed={seed} span={cov['span']}"
                )
                self.assertEqual(cov["occupied_bins"], cov["histogram_bins"], f"n={n}")

    def test_spread_is_deterministic_for_a_seed(self):
        for n in SIZES:
            self.assertEqual(dd.select_indices(n, 1000, 3), dd.select_indices(n, 1000, 3))

    def test_seed_changes_the_draw(self):
        self.assertNotEqual(
            dd.select_indices(163_591, 1000, 1), dd.select_indices(163_591, 1000, 2)
        )

    def test_picks_are_unique_in_range_and_sized(self):
        for n in SIZES:
            pos = dd.select_indices(n, 1000, 1)
            self.assertEqual(len(pos), min(n, 1000))
            self.assertEqual(len(set(pos)), len(pos))
            self.assertTrue(all(0 <= p < n for p in pos))

    def test_head_sampler_is_flagged_as_narrow(self):
        # The old behaviour: the coverage metric must expose it.
        pos = dd.select_indices(163_591, 1000, 1, sampler="head")
        self.assertLess(dd.coverage(pos, 163_591)["span"], dd.MIN_SPAN)

    def test_unknown_sampler_rejected(self):
        with self.assertRaises(ValueError):
            dd.select_indices(10, 5, 1, sampler="random")


def _records():
    """Spread picks over two classes with source numbers, as the downloader
    would produce them, plus one reference match bridging two blocks."""
    recs = []
    for label, prefix, n_rows in ((1, "drone", 163_591), (0, "nodrone", 16_729)):
        for p in dd.select_indices(n_rows, 1000, 1 + label):
            recs.append({"label": label, "prefix": prefix, "n": p, "match": ""})
    recs[0]["match"] = "ref:site2_take1"
    recs[500]["match"] = "ref:site2_take1"
    return recs


class GroupingTest(unittest.TestCase):
    """The span check alone passes with full recording leakage; these do not."""

    def test_manifest_has_group_column(self):
        self.assertEqual(dd.LABELS_HEADER[:2], ["path", "label"])
        self.assertIn("group", dd.LABELS_HEADER)
        for col in ("group", "md5", "content_md5", "source_path", "duration_s"):
            self.assertIn(col, dd.INDEX_HEADER)

    def test_adjacent_source_numbers_share_a_group(self):
        recs = [{"prefix": "drone", "n": n, "match": ""} for n in (1000, 1001, 1499, 1500)]
        g = dd.assign_groups(recs, block=500)
        self.assertEqual(g[0], g[1])
        self.assertEqual(g[1], g[2])
        self.assertNotEqual(g[2], g[3])

    def test_matched_clips_merge_their_blocks(self):
        recs = _records()
        g = dd.assign_groups(recs)
        self.assertEqual(g[0], g[500])
        self.assertEqual(g[0], "ref:site2_take1")

    def test_grouped_split_shares_no_group(self):
        recs = _records()
        groups = dd.assign_groups(recs)
        labels = [r["label"] for r in recs]
        for seed in (1, 2, 3):
            tr, te = dd.group_split(groups, labels, 0.7, seed)
            self.assertEqual(sorted(tr + te), list(range(len(recs))))
            self.assertFalse({groups[i] for i in tr} & {groups[i] for i in te}, f"seed {seed}")
            for side in (tr, te):
                self.assertEqual({labels[i] for i in side}, {0, 1})

    def test_source_key_parses_dads_names(self):
        self.assertEqual(dd.source_key("drone-126558.wav", 7), ("drone", 126558))
        self.assertEqual(dd.source_key(None, 7), ("stream", 7))

    def test_reference_recording_strips_segment(self):
        self.assertEqual(dd.reference_recording("site2_take1_003_.wav"), "site2_take1")
        self.assertEqual(dd.reference_recording("take.wav"), "take")


if __name__ == "__main__":
    unittest.main()
