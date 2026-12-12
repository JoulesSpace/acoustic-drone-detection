#!/usr/bin/env python3
"""Mark DADS subset clips that match a local exclusion reference folder.

Every audio file under the reference folder (searched recursively) is hashed
two ways: md5 of the file bytes, and md5 of the decoded 16-bit PCM samples
(so a re-encoded or re-wrapped copy of the same samples still matches). A DADS
row is excluded when

* `bytes`: the md5 of its original WAV (`sampling_index.csv` `md5`) or of the
  local clip file equals a reference file md5,
* `pcm`: its decoded-sample md5 (`content_md5`, or recomputed from the local
  clip) equals a reference PCM md5, or
* `attribution`: the download already attributed it to a local reference
  recording (a non-empty `*_match` column other than `esc50_match`).

Rows sharing a recording `group` with a matching row are excluded too
(`exclusion_reason=reference_group`), so no part of a matched recording stays.

Matching rows get `excluded=1`, `exclusion_reason=reference_match` in
`labels.csv` and `sampling_index.csv`; the counts go into `sampling.json`
under `exclusion`, which drone-bench copies into every result's `run_meta`.
Audio files are never deleted. Re-running recomputes the marks from scratch.

Stdlib only for WAV references (`soundfile` is used for other formats when
installed):
    python3 scripts/exclude_dads.py --data data/dads --reference <dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import sys
import wave

AUDIO_EXTS = {".wav", ".wave", ".flac", ".ogg", ".aif", ".aiff"}
REASON = "reference_match"
GROUP_REASON = "reference_group"
EXCLUSION_COLS = ["excluded", "exclusion_reason"]
# Columns of sampling_index.csv that name a matched source but are not the
# exclusion reference (ESC-50 duplicates stay in, they are grouped instead).
NON_REFERENCE_MATCH_COLS = {"esc50_match"}


def pcm_md5(data: bytes) -> str | None:
    """md5 of the decoded samples as little-endian int16 (header-independent).

    16-bit PCM WAV is read with the stdlib, which skips extra RIFF chunks, so a
    re-wrapped file with the same samples gives the same hash. Other formats
    and sample widths go through `soundfile` when it is installed. Returns
    `None` if the audio cannot be decoded.
    """
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() == 2 and w.getcomptype() == "NONE":
                return hashlib.md5(w.readframes(w.getnframes())).hexdigest()
    except (wave.Error, EOFError):
        pass
    try:
        import soundfile as sf

        arr, _sr = sf.read(io.BytesIO(data), dtype="int16", always_2d=False)
        return hashlib.md5(arr.astype("<i2").tobytes()).hexdigest()
    except Exception:  # not decodable here: the byte md5 still counts
        return None


def reference_index(folder: pathlib.Path) -> tuple[set[str], set[str], int]:
    """(byte md5s, PCM md5s, files hashed) of every audio file under `folder`."""
    byte_md5s: set[str] = set()
    pcm_md5s: set[str] = set()
    n = 0
    for f in sorted(folder.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in AUDIO_EXTS:
            continue
        data = f.read_bytes()
        n += 1
        byte_md5s.add(hashlib.md5(data).hexdigest())
        p = pcm_md5(data)
        if p:
            pcm_md5s.add(p)
    return byte_md5s, pcm_md5s, n


def match_row(row: dict, clip: pathlib.Path | None, byte_md5s: set[str],
              pcm_md5s: set[str]) -> list[str]:
    """Ways a manifest row matches the reference: subset of bytes/pcm/attribution."""
    hits = []
    data = clip.read_bytes() if clip is not None and clip.is_file() else None
    file_md5 = hashlib.md5(data).hexdigest() if data is not None else None
    if row.get("md5") in byte_md5s or (file_md5 and file_md5 in byte_md5s):
        hits.append("bytes")
    cmd5 = row.get("content_md5")
    if (cmd5 and cmd5 in pcm_md5s) or (data is not None and pcm_md5(data) in pcm_md5s):
        hits.append("pcm")
    if any(v for k, v in row.items()
           if k and k.endswith("_match") and k not in NON_REFERENCE_MATCH_COLS):
        hits.append("attribution")
    return hits


def _read_csv(path: pathlib.Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def _write_csv(path: pathlib.Path, header: list[str], rows: list[dict]) -> None:
    for c in EXCLUSION_COLS:
        if c not in header:
            header.append(c)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def apply_exclusion(data_dir: pathlib.Path, reference: pathlib.Path) -> dict:
    """Mark matching rows of `<data_dir>/labels.csv` (and `sampling_index.csv`)
    and record the counts in `sampling.json`. Returns the summary."""
    if not reference.is_dir():
        raise FileNotFoundError(f"exclusion reference folder not found: {reference}")
    byte_md5s, pcm_md5s, n_ref = reference_index(reference)

    lab_header, lab_rows = _read_csv(data_dir / "labels.csv")
    idx_path = data_dir / "sampling_index.csv"
    idx_header, idx_rows = _read_csv(idx_path) if idx_path.exists() else ([], [])
    idx_by_path = {r["path"]: r for r in idx_rows}

    counts = {"bytes": 0, "pcm": 0, "attribution": 0}
    per_class: dict[str, dict[str, int]] = {}
    excluded_paths = set()
    for row in lab_rows:
        info = {**row, **idx_by_path.get(row["path"], {})}
        hits = match_row(info, data_dir / row["path"], byte_md5s, pcm_md5s)
        for h in hits:
            counts[h] += 1
        cls = "drone" if str(row.get("label")).strip() == "1" else "nondrone"
        pc = per_class.setdefault(cls, {"before": 0, "after": 0})
        pc["before"] += 1
        if hits:
            excluded_paths.add(row["path"])
        else:
            pc["after"] += 1

    # Extend to whole recording groups: a group with any matched clip goes.
    hit_groups = {r.get("group") for r in lab_rows
                  if r["path"] in excluded_paths and r.get("group")}
    group_paths = {r["path"] for r in lab_rows
                   if r.get("group") in hit_groups and r["path"] not in excluded_paths}
    for row in lab_rows:
        if row["path"] in group_paths:
            cls = "drone" if str(row.get("label")).strip() == "1" else "nondrone"
            per_class[cls]["after"] -= 1
    n_matched = len(excluded_paths)
    excluded_paths |= group_paths

    for rows in (lab_rows, idx_rows):
        for r in rows:
            p = r["path"]
            r["excluded"] = "1" if p in excluded_paths else "0"
            r["exclusion_reason"] = (GROUP_REASON if p in group_paths
                                     else REASON if p in excluded_paths else "")
    _write_csv(data_dir / "labels.csv", lab_header, lab_rows)
    if idx_rows:
        _write_csv(idx_path, idx_header, idx_rows)

    summary = {
        "method": "md5 of file bytes and md5 of decoded int16 samples of every audio file "
                  "in a local exclusion reference folder, plus rows the download attributed "
                  "to that reference, extended to every clip of a matched recording group; "
                  "excluded rows are marked excluded=1 and skipped by every loader",
        "reason": REASON,
        "reference_files_hashed": n_ref,
        "matched_by_bytes": counts["bytes"],
        "matched_by_pcm": counts["pcm"],
        "matched_by_attribution": counts["attribution"],
        "matched": n_matched,
        "excluded_by_group": len(group_paths),
        "excluded": len(excluded_paths),
        "rows_before": len(lab_rows),
        "rows_after": len(lab_rows) - len(excluded_paths),
        "classes": per_class,
    }
    sj = data_dir / "sampling.json"
    meta = json.loads(sj.read_text()) if sj.exists() else {}
    meta["exclusion"] = summary
    sj.write_text(json.dumps(meta, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dads", help="DADS subset folder (labels.csv)")
    ap.add_argument("--reference", required=True,
                    help="local exclusion reference folder (audio files, searched recursively)")
    args = ap.parse_args()
    try:
        s = apply_exclusion(pathlib.Path(args.data), pathlib.Path(args.reference))
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
