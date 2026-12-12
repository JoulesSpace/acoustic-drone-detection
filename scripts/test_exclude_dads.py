"""Tests for the DADS exclusion-reference matcher (scripts/exclude_dads.py).

Stdlib only:
    python3 -m unittest scripts/test_exclude_dads.py
"""
import csv
import json
import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import exclude_dads as ex  # noqa: E402


def pcm(seed: int, n: int = 1600) -> bytes:
    """Deterministic int16 samples."""
    x, out = seed or 1, []
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append((x >> 8) % 20000 - 10000)
    return struct.pack(f"<{n}h", *out)


def wav(samples: bytes, extra_chunk: bytes = b"", sr: int = 16000) -> bytes:
    """Mono 16-bit PCM WAV; `extra_chunk` (already framed) goes before `data`."""
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + extra_chunk
    body += b"data" + struct.pack("<I", len(samples)) + samples
    return b"RIFF" + struct.pack("<I", len(body)) + body


def list_chunk(text: bytes) -> bytes:
    payload = b"INFO" + b"ICMT" + struct.pack("<I", len(text)) + text
    return b"LIST" + struct.pack("<I", len(payload)) + payload


class MatcherTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        self.ref = root / "ref"
        (self.ref / "sub").mkdir(parents=True)
        (self.ref / "sub" / "a.wav").write_bytes(wav(pcm(1)))
        (self.ref / "b.wav").write_bytes(wav(pcm(2)))
        self.data = root / "dads"
        (self.data / "drone").mkdir(parents=True)
        (self.data / "nondrone").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def index(self):
        return ex.reference_index(self.ref)

    def clip(self, name: str, data: bytes) -> pathlib.Path:
        p = self.data / name
        p.write_bytes(data)
        return p

    def test_identical_bytes_match(self):
        b, p, n = self.index()
        self.assertEqual(n, 2)
        hits = ex.match_row({}, self.clip("drone/0.wav", wav(pcm(1))), b, p)
        self.assertIn("bytes", hits)
        self.assertIn("pcm", hits)

    def test_rewrapped_same_pcm_matches(self):
        b, p, _ = self.index()
        rewrapped = wav(pcm(2), extra_chunk=list_chunk(b"re-wrapped copy!"))
        self.assertNotEqual(rewrapped, wav(pcm(2)))
        hits = ex.match_row({}, self.clip("drone/1.wav", rewrapped), b, p)
        self.assertEqual(hits, ["pcm"])

    def test_different_audio_does_not_match(self):
        b, p, _ = self.index()
        hits = ex.match_row({}, self.clip("drone/2.wav", wav(pcm(3))), b, p)
        self.assertEqual(hits, [])

    def test_manifest_hashes_and_attribution(self):
        b, p, _ = self.index()
        other = self.clip("drone/3.wav", wav(pcm(4)))
        import hashlib
        md5 = hashlib.md5(wav(pcm(1))).hexdigest()
        self.assertEqual(ex.match_row({"md5": md5}, other, b, p), ["bytes"])
        self.assertEqual(ex.match_row({"local_match": "ref:x"}, other, b, p), ["attribution"])
        self.assertEqual(ex.match_row({"esc50_match": "esc50:y"}, other, b, p), [])

    def test_apply_marks_rows_and_records_counts(self):
        self.clip("drone/00000.wav", wav(pcm(1)))
        self.clip("drone/00001.wav", wav(pcm(5)))
        self.clip("nondrone/00000.wav", wav(pcm(6)))
        with open(self.data / "labels.csv", "w", newline="") as f:
            csv.writer(f).writerows([
                ["path", "label", "group"],
                ["drone/00000.wav", 1, "drone:0"],
                ["drone/00001.wav", 1, "drone:0"],
                ["nondrone/00000.wav", 0, "no-drone:0"],
            ])
        (self.data / "sampling.json").write_text(json.dumps({"sampler": "spread"}))
        s = ex.apply_exclusion(self.data, self.ref)
        # drone/00001 is unmatched but shares the matched recording group.
        self.assertEqual((s["matched"], s["excluded_by_group"], s["excluded"]), (1, 1, 2))
        self.assertEqual((s["rows_before"], s["rows_after"]), (3, 1))
        self.assertEqual(s["classes"]["drone"], {"before": 2, "after": 0})
        self.assertEqual(s["classes"]["nondrone"], {"before": 1, "after": 1})
        with open(self.data / "labels.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["excluded"] for r in rows], ["1", "1", "0"])
        self.assertEqual(rows[0]["exclusion_reason"], ex.REASON)
        self.assertEqual(rows[1]["exclusion_reason"], ex.GROUP_REASON)
        self.assertEqual(rows[0]["group"], "drone:0")
        meta = json.loads((self.data / "sampling.json").read_text())
        self.assertEqual(meta["sampler"], "spread")
        self.assertEqual(meta["exclusion"]["excluded"], 2)
        # Idempotent.
        self.assertEqual(ex.apply_exclusion(self.data, self.ref)["excluded"], 2)


if __name__ == "__main__":
    unittest.main()
