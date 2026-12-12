"""Dataset loading that mirrors the Rust harness bit for bit where it matters.

Comparability with the Rust bins is the whole point, so this module copies:

* the manifest reader (`Dataset::load_csv`): `path,label`, header skipped,
  WAV decoded to mono float in [-1, 1] by channel averaging;
* the stratified split (`Dataset::split`): xorshift32 seeded with max(seed, 1),
  Fisher-Yates per class (class 0 first, then 1, one RNG stream), first
  `floor(n * frac)` of each class go to the fit side;
* the 44.1 kHz -> 16 kHz front-end of `xeval` / `heldout-local`: box low-pass of
  width floor(src/dst) followed by linear interpolation;
* the test sets: ESC-50 classes (sorted, 40 per class), DroneAudioSet 1 s
  windows from its manifest, and the optional local folders: drone recordings
  for `heldout-local` (`<dir>/<model>/*.wav`) and for `xeval` (any WAVs under
  one folder, searched recursively; stride subsample to 600 windows), all cut
  into 1 s windows.

So every model sees the same 16 kHz band-limited audio the Rust detectors see;
any model-specific resampling happens afterwards (see models.py).
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

TARGET_SR = 16_000

# xeval negatives (hard + extra) and heldout-local negatives (confusable + control).
XEVAL_NEG = ["airplane", "helicopter", "engine", "chainsaw", "wind", "crackling_fire",
             "rain", "sea_waves", "clapping", "dog"]
LOCAL_NEG = ["airplane", "helicopter", "engine", "chainsaw", "wind",
                 "rain", "sea_waves", "clapping"]
ESC50_ALL_NEG = sorted(set(XEVAL_NEG) | set(LOCAL_NEG))


@dataclass
class Clip:
    id: str
    audio: np.ndarray  # float32 mono, TARGET_SR unless noted
    sr: int
    label: int
    meta: dict = field(default_factory=dict)


def read_mono_wav(path: str) -> tuple[np.ndarray, int]:
    """Same semantics as the Rust `read_mono_wav` (hound): ints scaled by
    2^(bits-1), floats as-is, channels averaged."""
    # soundfile's PCM -> float conversion also divides by 2^(bits-1).
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(axis=1).astype(np.float32), sr


def box_lowpass(x: np.ndarray, width: int) -> np.ndarray:
    """Centered moving average, window clamped at the ends (Rust box_lowpass)."""
    w = max(width, 1)
    half = w // 2
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    i = np.arange(n)
    lo = np.maximum(i - half, 0)
    hi = np.minimum(i + half, n - 1)
    return ((c[hi + 1] - c[lo]) / (hi - lo + 1)).astype(np.float32)


def resample_rust(x: np.ndarray, src: int, dst: int = TARGET_SR) -> np.ndarray:
    """Port of the xeval / heldout-local resampler."""
    if src == dst or len(x) == 0:
        return x.astype(np.float32)
    filt = box_lowpass(x, src // dst) if src > dst and src // dst > 1 else x
    ratio = src / dst
    out_len = int(np.floor(len(x) / ratio))
    pos = np.arange(out_len, dtype=np.float64) * ratio
    i0 = np.floor(pos).astype(np.int64)
    frac = (pos - i0).astype(np.float32)
    a = filt[np.minimum(i0, len(filt) - 1)]
    b = filt[np.minimum(i0 + 1, len(filt) - 1)]
    return (a + (b - a) * frac).astype(np.float32)


# ---------------------------------------------------------------------------
# Split (Dataset::split)
# ---------------------------------------------------------------------------

class XorShift32:
    def __init__(self, seed: int):
        self.s = max(seed, 1) & 0xFFFFFFFF

    def next(self) -> int:
        x = self.s
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.s = x
        return x


def stratified_split(labels: list[int], train_frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Indices (fit, rest) in the same order the Rust split emits them."""
    rng = XorShift32(seed)
    fit, rest = [], []
    for cls in (0, 1):
        idx = [i for i, y in enumerate(labels) if y == cls]
        for i in range(len(idx) - 1, 0, -1):
            j = rng.next() % (i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        cut = int(np.float32(len(idx)) * np.float32(train_frac))
        fit.extend(idx[:cut])
        rest.extend(idx[cut:])
    return fit, rest


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _manifest_rows(root: str, manifest: str = "labels.csv") -> list[dict]:
    """Rows of a `labels.csv` as dicts. Columns by header name (`path,label`
    plus optional `group`, `excluded`, `exclusion_reason`); headerless files
    are positional `path,label[,group]`."""
    with open(os.path.join(root, manifest), newline="") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    if not lines:
        return []
    if lines[0].strip().lower().startswith("path"):
        return [{k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
                for r in csv.DictReader(lines)]
    names = ["path", "label", "group"]
    return [dict(zip(names, (c.strip() for c in ln.split(",")))) for ln in lines]


def _is_excluded(row: dict) -> bool:
    return row.get("excluded", "").lower() in ("1", "true", "yes")


def excluded_paths(root: str, manifest: str = "labels.csv") -> set[str]:
    """Manifest paths marked `excluded=1` (scripts/exclude_dads.py)."""
    return {r["path"] for r in _manifest_rows(root, manifest) if _is_excluded(r)}


def manifest_exclusion(root: str, manifest: str = "labels.csv") -> dict:
    """Rows before / after exclusion and reference matches, as in Rust `run_meta`."""
    rows = _manifest_rows(root, manifest)
    excl = [r for r in rows if _is_excluded(r)]
    return {
        "dads_excluded_reference_matches": sum(
            1 for r in excl if r.get("exclusion_reason", "reference_match") in ("", "reference_match")),
        "dads_rows_before_exclusion": len(rows),
        "dads_rows_after_exclusion": len(rows) - len(excl),
    }


def load_manifest(root: str, manifest: str = "labels.csv") -> list[Clip]:
    """`Dataset::load_csv`: native sample rate kept (DADS and DAS are 16 kHz).
    Rows marked `excluded=1` are skipped; a `group` column is kept in the id as
    `<path>|g=<group>` like the Rust loader."""
    out = []
    for r in _manifest_rows(root, manifest):
        if _is_excluded(r):
            continue
        path = r["path"]
        x, sr = read_mono_wav(os.path.join(root, path))
        cid = f"{path}|g={r['group']}" if r.get("group") else path
        out.append(Clip(cid, x, sr, int(r["label"])))
    return out


def has_wavs(root: str) -> bool:
    """True if `root` exists and holds at least one WAV (searched recursively)."""
    return os.path.isdir(root) and any(
        f.lower().endswith(".wav") for _d, _s, files in os.walk(root) for f in files)


def load_wav_folder(root: str, label: int = 1, prefix: str = "pos", max_clips: int = 600,
                    window_secs: float = 1.0) -> list[Clip]:
    """Port of the Rust `dataset::load_wav_folder` (the `xeval --positives` loader):
    every WAV under `root` (recursive, sorted by path) in 1 s windows, ids
    `<prefix>/<relative path>#<w>`, then an evenly strided subset of `max_clips`."""
    win = int(window_secs * TARGET_SR)
    paths = sorted(
        (os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")
         for d, _s, files in os.walk(root) for f in files if f.lower().endswith(".wav")),
        key=lambda r: r.split("/"))
    out = []
    for rel in paths:
        stem = rel[: -len(".wav")]
        cat = rel.split("/")[0] if "/" in rel else "local"
        x, sr = read_mono_wav(os.path.join(root, rel))
        x = resample_rust(x, sr)
        n_full = len(x) // win
        for w in range(n_full):
            out.append(Clip(f"{prefix}/{stem}#{w}", x[w * win:(w + 1) * win], TARGET_SR,
                            label, {"category": cat}))
        if n_full == 0 and len(x) > 0 and len(x) >= win // 2:
            out.append(Clip(f"{prefix}/{stem}#0", x, TARGET_SR, label, {"category": cat}))
    if max_clips and len(out) > max_clips:
        stride = -(-len(out) // max_clips)
        out = out[::stride][:max_clips]
    return out


def load_esc50(root: str, classes: list[str], per_class: int = 40) -> list[Clip]:
    by_class: dict[str, list[str]] = {}
    with open(os.path.join(root, "meta", "esc50.csv"), newline="") as f:
        r = csv.reader(f)
        next(r)
        for cols in r:
            if len(cols) >= 4 and cols[3].strip() in classes:
                by_class.setdefault(cols[3].strip(), []).append(cols[0].strip())
    out = []
    for cat in sorted(by_class):
        for fn in sorted(by_class[cat])[:per_class]:
            x, sr = read_mono_wav(os.path.join(root, "audio", fn))
            out.append(Clip(f"esc50/{cat}/{fn}", resample_rust(x, sr), TARGET_SR, 0,
                            {"category": cat}))
    return out


def has_model_dirs(root: str) -> bool:
    """True if `root` exists and holds at least one sub-folder."""
    return os.path.isdir(root) and any(
        os.path.isdir(os.path.join(root, d)) for d in os.listdir(root))


def load_model_dirs(root: str, window_secs: float = 1.0) -> list[Clip]:
    """Port of the Rust `heldout-local` loader: `<root>/<model>/*.wav`, label 1."""
    win = int(window_secs * TARGET_SR)
    out = []
    for model in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        mdir = os.path.join(root, model)
        for fn in sorted(f for f in os.listdir(mdir) if f.lower().endswith(".wav")):
            stem = fn[:-4]
            x, sr = read_mono_wav(os.path.join(mdir, fn))
            x = resample_rust(x, sr)
            n_full = len(x) // win
            for w in range(n_full):
                out.append(Clip(f"local/{model}/{stem}#{w}", x[w * win:(w + 1) * win],
                                TARGET_SR, 1, {"model": model}))
            if n_full == 0 and len(x) >= win // 2 and len(x) > 0:
                out.append(Clip(f"local/{model}/{stem}#0", x, TARGET_SR, 1, {"model": model}))
    return out


def recording_key(clip_id: str) -> str:
    """Rust `recording_key`: strip `__wNN` window suffix and `#N` window index."""
    if "|g=" in clip_id:
        return clip_id.split("|g=", 1)[1]
    return clip_id.split("__w")[0].split("#")[0]
