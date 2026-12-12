#!/usr/bin/env python3
"""Download a balanced, group-annotated SUBSET of DADS into ./data.

DADS (geronimobasso/drone-audio-detection-samples) is 6.81 GB and very class-
imbalanced (~164k drone / ~17k no-drone). Two facts shape this script:

* **Source order.** Every row carries its original file name in `audio.path`,
  e.g. `drone-126558.wav`. The number is the position in the merge, so runs of
  adjacent numbers are segments cut from one source recording. The HF stream is
  ordered by label and then by the file name as a string, so "the first N per
  class" draws from one narrow block of sources.
* **Recording-level leakage.** Short segments of one recording are near
  duplicates, and DADS also contains clips of other public sets (ESC-50 among
  them) verbatim. A split by clip puts one recording on both sides.

What the default `spread` sampler does:
1. Reads only `audio.path` and `label` for all rows (cached in
   `<out>/_row_cache.json`, the slow part), orders each class by source number.
2. Picks `--per-class` rows per class, one seeded random row per equal stratum
   of that order ([`select_indices`]); refuses a pick that spans less than
   `MIN_SPAN` of the class.
3. Fetches only the parquet row groups that hold a pick, writes 16-bit WAVs, and
   records per clip: source path, duration, md5 of the original WAV bytes, md5 of
   the decoded int16 samples, and a recording `group` ([`assign_groups`]):
   blocks of `GROUP_BLOCK` adjacent source numbers, merged with the ESC-50
   `src_file` or local reference recording of any clip whose audio is identical
   to a file in a local checkout (`--esc50`, `--reference`).

`--sampler head` reproduces the old first-N-per-class subset for comparison.
`--exclude-reference <dir>` then marks clips that match a local exclusion
reference folder (`scripts/exclude_dads.py`, also runnable on its own).

Run via the `data` compose service (docker-first):
    docker compose run --rm data --per-class 1000

Output layout:
    data/dads/{drone,nondrone}/00000.wav ...
    data/dads/labels.csv          (path,label,group[,excluded,exclusion_reason] -
                                   read by drone-bench, which skips excluded rows and
                                   splits and bootstraps by group)
    data/dads/sampling.json       (sampler, seed, coverage, grouping method and
                                   counts; drone-bench checks it, copies it into
                                   run_meta)
    data/dads/sampling_index.csv  (per clip: group, stream index, source path,
                                   duration, md5s, ESC-50 / local reference matches)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import random
import re
import sys

DATASET = "geronimobasso/drone-audio-detection-samples"
HIST_BINS = 20
# Minimum fraction of a class (in source order) the picks must span. drone-bench
# applies the same threshold when it reads sampling.json.
MIN_SPAN = 0.8
# Adjacent source numbers per recording group. Conservative: a block holds far
# more segments than one recording normally yields, so most recordings sit in a
# single group (a few straddle two blocks).
GROUP_BLOCK = 500
LABELS_HEADER = ["path", "label", "group"]
INDEX_HEADER = [
    "path", "label", "group", "stream_index", "source_path", "duration_s",
    "md5", "content_md5", "local_match", "esc50_match",
]
# Source-id prefixes of verbatim matches; they name the merged group.
MATCH_PREFIXES = ("esc50:", "ref:")
SOURCE_RE = re.compile(r"^(?P<prefix>.*?)[-_]?(?P<n>\d+)\.wav$")


def select_indices(n_rows: int, per_class: int, seed: int, sampler: str = "spread") -> list[int]:
    """Positions (0..n_rows-1, within one class in source order) to keep.

    `spread`: one seeded pick from each of `per_class` equal strata, so the
    picks cover the whole class. `head`: the first `per_class` rows (the old,
    biased behaviour). Pure and deterministic for a given seed.
    """
    if sampler == "head":
        return list(range(min(per_class, n_rows)))
    if sampler != "spread":
        raise ValueError(f"unknown sampler {sampler!r}")
    if per_class >= n_rows:
        return list(range(n_rows))
    rng = random.Random(seed)
    out = []
    for s in range(per_class):
        a = s * n_rows // per_class
        b = (s + 1) * n_rows // per_class
        out.append(rng.randrange(a, b))
    return out


def coverage(positions: list[int], n_rows: int, bins: int = HIST_BINS) -> dict:
    """Spread of kept positions over a class of `n_rows` rows.

    `span` = (last - first + 1) / n_rows; `histogram` counts picks in `bins`
    equal slices of the class; `occupied_bins` = non-empty slices.
    """
    hist = [0] * bins
    for p in positions:
        hist[min(bins - 1, p * bins // max(1, n_rows))] += 1
    span = (max(positions) - min(positions) + 1) / n_rows if positions and n_rows else 0.0
    return {
        "span": round(span, 4),
        "histogram_bins": bins,
        "histogram": hist,
        "occupied_bins": sum(1 for h in hist if h),
    }


def source_key(path: str | None, stream_index: int) -> tuple[str, int]:
    """(prefix, number) from a DADS source file name; stream index if absent."""
    m = SOURCE_RE.match(path or "")
    if m:
        return m.group("prefix"), int(m.group("n"))
    return "stream", stream_index


def assign_groups(records: list[dict], block: int = GROUP_BLOCK) -> list[str]:
    """Recording group per record.

    Each record has `prefix`, `n` (source number) and optional `match` (a
    source id such as `esc50:<src_file>` or `ref:<recording>`). The base
    group is `<prefix>:<n // block>`; base groups that contain a matched clip
    take the match id, and base groups linked through one match id are merged
    (union-find), so a duplicated recording never ends up in two groups.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Prefer a match id as the representative name.
            if ra.startswith(MATCH_PREFIXES):
                parent[rb] = ra
            else:
                parent[ra] = rb

    base = [f"{r['prefix']}:{r['n'] // block:05d}" for r in records]
    for b, r in zip(base, records):
        find(b)
        if r.get("match"):
            union(r["match"], b)
    return [find(b) for b in base]


def group_split(groups: list[str], labels: list[int], train_frac: float, seed: int):
    """Stratified group-disjoint split of record indices (mirrors the Rust
    `Dataset::group_split`). Returns (train_idx, test_idx)."""
    rng = random.Random(seed)
    train, test = [], []
    for c in sorted(set(labels)):
        by_g: dict[str, list[int]] = {}
        for i, (g, y) in enumerate(zip(groups, labels)):
            if y == c:
                by_g.setdefault(g, []).append(i)
        keys = sorted(by_g)
        rng.shuffle(keys)
        total = sum(len(v) for v in by_g.values())
        taken = 0
        for k in keys:
            if taken < round(total * train_frac):
                train += by_g[k]
                taken += len(by_g[k])
            else:
                test += by_g[k]
    return train, test


def reference_recording(file_name: str) -> str:
    """Recording of a segment file: a trailing `_<number>` segment index is
    dropped, e.g. `site2_take1_003_.wav` -> `site2_take1`."""
    stem = file_name.removesuffix(".wav").rstrip("_")
    head, _, tail = stem.rpartition("_")
    return head if head and tail.isdigit() else stem


def content_md5(data: bytes) -> str:
    """md5 of the decoded int16 samples (header-independent)."""
    import soundfile as sf

    arr, _sr = sf.read(io.BytesIO(data), dtype="int16", always_2d=False)
    return hashlib.md5(arr.tobytes()).hexdigest()


def reference_hashes(reference: pathlib.Path | None, esc50: pathlib.Path) -> dict[str, str]:
    """md5 and content md5 of ESC-50 / local reference files -> source id."""
    out: dict[str, str] = {}
    ref_files = sorted(reference.glob("**/*.wav")) if reference and reference.is_dir() else []
    for wav in ref_files:
        data = wav.read_bytes()
        sid = f"ref:{reference_recording(wav.name)}"
        out[hashlib.md5(data).hexdigest()] = sid
        try:
            out[content_md5(data)] = sid
        except Exception:  # unreadable reference file: raw md5 still counts
            pass
    meta = esc50 / "meta" / "esc50.csv"
    if meta.exists():
        with open(meta) as f:
            for row in csv.DictReader(f):
                wav = esc50 / "audio" / row["filename"]
                if wav.exists():
                    data = wav.read_bytes()
                    sid = f"esc50:{row['src_file']}"
                    out[hashlib.md5(data).hexdigest()] = sid
                    out[content_md5(data)] = sid
    return out


def read_rows(fs, shard: str) -> tuple[list[int], list[int], list[str | None]]:
    """Labels, row-group sizes and source paths of one shard (no audio bytes)."""
    import pyarrow.parquet as pq

    # Small blocks: these column chunks are tiny, the default 5 MB readahead
    # would pull the neighbouring audio along with them.
    with fs.open(shard, "rb", block_size=256 * 1024) as fh:
        pf = pq.ParquetFile(fh)
        md = pf.metadata
        sizes = [md.row_group(g).num_rows for g in range(md.num_row_groups)]
        tbl = pf.read(columns=["audio.path", "label"])
    audio = tbl.column(0).to_pylist()
    paths = [a.get("path") if isinstance(a, dict) else a for a in audio]
    labels = [int(v) for v in tbl.column("label").to_pylist()]
    return labels, sizes, paths


def main() -> int:
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/dads", help="output directory")
    ap.add_argument("--per-class", type=int, default=1000, help="clips per class")
    ap.add_argument("--seed", type=int, default=1, help="sampler seed")
    ap.add_argument("--sampler", choices=["spread", "head"], default="spread")
    ap.add_argument("--esc50", default="data/esc50", help="ESC-50 checkout (optional)")
    ap.add_argument("--reference", default=None,
                    help="optional local folder of WAVs (searched recursively) that DADS may "
                         "contain verbatim; matching clips join that recording's group")
    ap.add_argument("--exclude-reference", default=None,
                    help="optional local exclusion reference folder: clips matching any audio "
                         "file in it are marked excluded=1 (see scripts/exclude_dads.py)")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    for sub in ("drone", "nondrone"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    fs = HfFileSystem()
    shards = sorted(fs.glob(f"datasets/{DATASET}/data/*.parquet"))
    print(f"{DATASET}: {len(shards)} shards; reading labels + source paths ...", flush=True)

    cache = out / "_row_cache.json"
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if cached and cached.get("shards") == shards:
        per_shard = cached["per_shard"]
    else:
        per_shard = [read_rows(fs, s) for s in shards]
        cache.write_text(json.dumps({"shards": shards, "per_shard": per_shard}))

    labels: list[int] = []
    paths: list[str | None] = []
    where: list[tuple[int, int]] = []
    rg_rows: list[list[int]] = []
    for si, (lab, sizes, pth) in enumerate(per_shard):
        rg_rows.append(sizes)
        labels.extend(lab)
        paths.extend(pth)
        where.extend((si, r) for r in range(len(lab)))
    print(f"  {len(labels)} rows: drone={labels.count(1)} nondrone={labels.count(0)}")

    # Each class in SOURCE order (prefix, number), not stream (string) order.
    by_class: dict[int, list[int]] = {}
    for c in (0, 1):
        rows = [i for i, v in enumerate(labels) if v == c]
        rows.sort(key=lambda i: source_key(paths[i], i))
        by_class[c] = rows

    picks: dict[int, list[int]] = {}
    cov: dict[int, dict] = {}
    for c in (0, 1):
        rows = by_class[c]
        pos = select_indices(len(rows), args.per_class, args.seed + c, args.sampler)
        picks[c] = [rows[p] for p in pos]
        cov[c] = coverage(pos, len(rows))
        if args.sampler == "spread" and cov[c]["span"] < MIN_SPAN:
            print(f"ERROR: class {c} picks span only {cov[c]['span']:.2f}", file=sys.stderr)
            return 2

    reference = pathlib.Path(args.reference) if args.reference else None
    refs = reference_hashes(reference, pathlib.Path(args.esc50))
    print(f"  {len(refs)} reference hashes from ESC-50 / local reference", flush=True)

    wanted: dict[int, dict[int, int]] = {}  # shard -> {row: stream_index}
    for c in (0, 1):
        for gi in picks[c]:
            si, r = where[gi]
            wanted.setdefault(si, {})[r] = gi
    counts = {0: 0, 1: 0}
    recs: list[dict] = []
    for si in sorted(wanted):
        bounds, acc = [], 0
        for n in rg_rows[si]:
            bounds.append((acc, acc + n))
            acc += n
        need = sorted(wanted[si])
        groups = sorted({g for r in need for g, (a, b) in enumerate(bounds) if a <= r < b})
        print(f"  {shards[si].rsplit('/', 1)[-1]}: {len(need)} clips, {len(groups)} row groups",
              flush=True)
        with fs.open(shards[si], "rb") as fh:
            pf = pq.ParquetFile(fh)
            for g in groups:
                a, b = bounds[g]
                tbl = pf.read_row_group(g, columns=["audio", "label"])
                audio = tbl.column("audio").to_pylist()
                lab = tbl.column("label").to_pylist()
                for r in need:
                    if not (a <= r < b):
                        continue
                    raw = audio[r - a].get("bytes")
                    if raw is None:
                        continue
                    label = int(lab[r - a])
                    gi = wanted[si][r]
                    arr, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    sub = "drone" if label == 1 else "nondrone"
                    rel = f"{sub}/{counts[label]:05d}.wav"
                    sf.write(str(out / rel), arr, sr, subtype="PCM_16")
                    counts[label] += 1
                    md5 = hashlib.md5(raw).hexdigest()
                    cmd5 = content_md5(raw)
                    match = refs.get(md5) or refs.get(cmd5) or ""
                    prefix, n = source_key(paths[gi], gi)
                    recs.append({
                        "path": rel, "label": label, "stream_index": gi,
                        "source_path": paths[gi] or "", "duration_s": round(len(arr) / sr, 4),
                        "md5": md5, "content_md5": cmd5, "prefix": prefix, "n": n,
                        "match": match,
                    })
        del pf

    groups = assign_groups(recs)
    for r, g in zip(recs, groups):
        r["group"] = g
        r["local_match"] = r["match"] if r["match"].startswith("ref:") else ""
        r["esc50_match"] = r["match"] if r["match"].startswith("esc50:") else ""

    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LABELS_HEADER)
        w.writerows([r[k] for k in LABELS_HEADER] for r in recs)
    with open(out / "sampling_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(INDEX_HEADER)
        w.writerows([r[k] for k in INDEX_HEADER] for r in recs)

    summary = {
        "dataset": DATASET,
        "sampler": args.sampler,
        "seed": args.seed,
        "per_class": args.per_class,
        "min_span": MIN_SPAN,
        "order": "source order: audio.path prefix + number (the merge position)",
        "grouping": {
            "method": f"blocks of {GROUP_BLOCK} adjacent source numbers per prefix, merged "
                      "with the ESC-50 src_file / local reference recording of any clip whose md5 "
                      "or decoded-sample md5 matches a local reference file",
            "block": GROUP_BLOCK,
            "n_groups": len(set(groups)),
            "local_matches": sum(1 for r in recs if r["local_match"]),
            "esc50_matches": sum(1 for r in recs if r["esc50_match"]),
            "reference_files_hashed": len(refs),
        },
        "stream_rows": len(labels),
        "classes": {},
    }
    for c, name in ((1, "drone"), (0, "nondrone")):
        rows = by_class[c]
        mine = [r for r in recs if r["label"] == c]
        nums = sorted(r["n"] for r in mine)
        summary["classes"][name] = {
            "available": len(rows),
            "kept": len(mine),
            "picked_source_number_range": [nums[0], nums[-1]] if nums else None,
            "n_groups": len({r["group"] for r in mine}),
            **cov[c],
        }
    (out / "sampling.json").write_text(json.dumps(summary, indent=2))

    print(f"wrote {len(recs)} clips to {out} (drone={counts[1]}, nondrone={counts[0]})")
    print(json.dumps({k: v for k, v in summary.items() if k != "classes"}, indent=1))
    print(json.dumps(summary["classes"], indent=1))
    if args.exclude_reference:
        from exclude_dads import apply_exclusion

        excl = apply_exclusion(out, pathlib.Path(args.exclude_reference))
        print(f"exclusion: {excl['excluded']} of {excl['rows_before']} clips marked excluded")
    if counts[0] < args.per_class or counts[1] < args.per_class:
        print("WARNING: did not reach --per-class for both classes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
