#!/usr/bin/env python3
"""Stream a capped, held-out SUBSET of DroneAudioSet into ./data.

DroneAudioSet (`ahlab-drone-project/DroneAudioSet`, HuggingFace, MIT) is 42.6 GB
of multi-mic, 16 kHz recordings made in a lab with real drones. It is NOT part
of the DADS merge, so it is a genuinely held-out source for both classes:

* `drone-only`        - drone rotor noise, no other source   -> label 1
* `drone-with-source` - drone noise + a played-back sound    -> label 1
* `source-only`       - played-back sounds / room silence     -> label 0

Each config is split into many parquet shards (~75-150 MB, 6 recordings each).
We never download the whole set: a deterministic, evenly spaced selection of
shards is fetched ONE AT A TIME, every recording is cut into a few 1 s mono
windows (first channel of the array), and the shard is deleted before the next
one is fetched. Total download is roughly `shards x ~110 MB`.

Run via the `data` image (docker-first), mounting the shared data folder:
    docker compose run --rm --entrypoint python data \
        scripts/download_droneaudioset.py --drone-shards 6 --source-shards 10

Output layout:
    data/droneaudioset/<config>/<recording-slug>__w<k>.wav
    data/droneaudioset/labels.csv   (header: path,label - what drone-bench reads)
    data/droneaudioset/meta.csv     (path,label,config,recording,shard)

The recording slug is the part of the filename before `__w`; the `dasheld`
bench bin uses it to group windows of one recording (cluster bootstrap).
"""
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import re
import shutil
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

REPO = "ahlab-drone-project/DroneAudioSet"
LABELS = {"drone-only": 1, "drone-with-source": 1, "source-only": 0}


def pick_evenly(items: list[str], k: int) -> list[str]:
    """Deterministic, evenly spaced selection of k items (covers conditions)."""
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return list(items)
    step = len(items) / k
    return [items[int(i * step + step / 2)] for i in range(k)]


def slugify(path: str) -> str:
    stem = path.rsplit(".", 1)[0]
    # Drop the top-level "<config>-recordings/" folder; keep the condition path.
    parts = stem.split("/")[1:] or [stem]
    return re.sub(r"[^A-Za-z0-9._-]+", "-", "_".join(parts))


def windows(n: int, win: int, k: int) -> list[int]:
    """Start offsets of up to k evenly spaced, non-overlapping windows."""
    n_full = n // win
    if n_full == 0:
        return []
    if n_full <= k:
        return [i * win for i in range(n_full)]
    step = n_full / k
    return [int(i * step) * win for i in range(k)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/droneaudioset", help="output directory")
    ap.add_argument("--drone-shards", type=int, default=6, help="drone-only shards")
    ap.add_argument("--mixed-shards", type=int, default=4, help="drone-with-source shards")
    ap.add_argument("--source-shards", type=int, default=10, help="source-only shards")
    ap.add_argument("--windows", type=int, default=10, help="1 s windows per recording")
    ap.add_argument("--window-secs", type=float, default=1.0)
    ap.add_argument(
        "--max-gb", type=float, default=4.0, help="stop fetching shards past this many GB"
    )
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    cache = out / "_shard_cache"
    out.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")
    )
    plan: list[tuple[str, str]] = []
    for config, k in (
        ("drone-only", args.drone_shards),
        ("drone-with-source", args.mixed_shards),
        ("source-only", args.source_shards),
    ):
        shards = [f for f in files if f.startswith(config + "/")]
        plan += [(config, s) for s in pick_evenly(shards, k)]

    rows: list[tuple[str, int, str, str, str]] = []
    fetched = 0
    for config, shard in plan:
        if fetched / 1e9 >= args.max_gb:
            print(f"hit --max-gb={args.max_gb}; stopping", file=sys.stderr)
            break
        print(f"fetching {shard} ...", flush=True)
        local = hf_hub_download(REPO, shard, repo_type="dataset", cache_dir=str(cache))
        fetched += os.path.getsize(local)
        (out / config).mkdir(exist_ok=True)
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=1):
            rec_path = batch.column("file_path")[0].as_py()
            audio = batch.column("audio")
            sr = int(audio.field("sampling_rate")[0].as_py())
            arr2d = audio.field("array")
            # list<list<double>>: rows = samples, inner = channels.
            inner = arr2d.flatten()
            n_samp = len(inner)
            flat = inner.flatten().to_numpy(zero_copy_only=False)
            n_ch = max(1, len(flat) // max(1, n_samp))
            mono = flat.reshape(n_samp, n_ch)[:, 0].astype(np.float32)
            slug = slugify(rec_path)
            win = int(args.window_secs * sr)
            for k, start in enumerate(windows(len(mono), win, args.windows)):
                rel = f"{config}/{slug}__w{k:02d}.wav"
                sf.write(str(out / rel), mono[start : start + win], sr, subtype="PCM_16")
                rows.append((rel, LABELS[config], config, slug, shard))
        shutil.rmtree(cache, ignore_errors=True)  # stream: drop the shard
        print(f"  total fetched {fetched / 1e9:.2f} GB, windows {len(rows)}", flush=True)

    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows((r[0], r[1]) for r in rows)
    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "config", "recording", "shard"])
        w.writerows(rows)

    n_pos = sum(r[1] for r in rows)
    print(f"wrote {len(rows)} windows ({n_pos} drone, {len(rows) - n_pos} no-drone) to {out}")
    print(f"downloaded {fetched / 1e9:.2f} GB in {len(plan)} shards (deleted after use)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
