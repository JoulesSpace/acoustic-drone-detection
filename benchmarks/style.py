#!/usr/bin/env python3
"""Shared visual language for every benchmark figure and the infographic.

One place decides colour, type, sizes, export and the small helpers every plot
script needs (direct end-labels, confidence intervals, fixture stamps), so all
figures read as one system.

Colour rules (method: form first, colour by job, validate, then mark specs):

* **Identity is categorical and fixed per approach.** The same approach wears
  the same hue in every figure, whatever its rank or which subset is shown.
  Colour follows the entity, never its rank.
* **Eight hues only, in the validated slot order.** The palette below is the
  dataviz reference palette (blue, orange, aqua, yellow, magenta, green,
  violet, red). It passes the lightness band, chroma floor, adjacent-pair CVD
  separation (worst dE 11.8 light / 10.1 dark) and normal-vision floor in both
  modes. Four light-mode hues sit below 3:1 on white, so every coloured series
  is also direct-labelled (identity is never colour alone).
* **Who gets a hue:** the approaches the honest story is about - the
  generalizers and the upstream comparator. Everything else (naive baselines
  and template matchers) is drawn in neutral grey, so it reads as context.
* Text always wears the ink tokens, never the series colour.

Export: PNG (README) and SVG (print / papers) for every figure, light theme by
default and a separately stepped dark theme on request (``--theme dark|both``).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_PLOTS = ROOT / "plots"

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

# Categorical slots, validated order. Light and dark are the same eight hues,
# each stepped for its own surface (not an automatic flip).
SLOTS_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SLOTS_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05",
              "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]

THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",       # primary text
        "ink2": "#666666",      # axis ticks, titles, subtitles, notes
        "grid": "#e7e7e7",      # hairline grid
        "axis": "#c2c2c2",      # baseline / spines
        "grey": "#8c8c8c",      # a grey *series* (baseline approaches)
        "context": "#d4d4d4",   # de-emphasised context marks
        "band_alpha": 0.16,
        "slots": SLOTS_LIGHT,
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "grey": "#7a7a7a",
        "context": "#3a3a3a",
        "band_alpha": 0.22,
        "slots": SLOTS_DARK,
    },
}

# Approach -> categorical slot (0-based). Ordered by the story: the best
# leakage-proof ranker first, the upstream comparator last (slot 8, red).
# Approaches not listed are context and render in neutral grey.
APPROACH_SLOT = {
    "hps": 0,                   # blue    harmonic comb, robust physics ranker
    "sentry": 1,                # orange  recall-first ensemble
    "fusion": 2,                # aqua    logistic stack
    "feature_fusion": 3,        # yellow  fused features + logistic
    "envelope_periodicity": 4,  # magenta rotor AM periodicity
    "physics_fused": 5,         # green   physics feature fusion
    "mfcc_lr": 6,               # violet  MFCC + logistic
    "mel_cnn": 7,               # red     upstream mel-CNN baseline
}

# Display names (plain ASCII, no em-dash anywhere).
DISPLAY = {
    "mel_cnn": "mel-CNN (upstream)",
    "envelope_periodicity": "envelope_periodicity",
}

TIER_MARKER = {"tiny-edge": "^", "balanced": "o", "max-accuracy": "s"}
TIER_LABEL = {"tiny-edge": "tiny-edge (MCU)", "balanced": "balanced (phone / Pi)",
              "max-accuracy": "max-accuracy (server)"}

# Sizes (inches) and type. One column = README half-width; wide = full width.
SIZE_COL = (7.2, 4.6)
SIZE_WIDE = (11.0, 5.2)
DPI_PNG = 200
FONT_BASE = 9.0
FONT_TITLE = 12.5
FONT_SUB = 9.0
FONT_NOTE = 7.5
LW = 2.0          # data line width (pt)
LW_CONTEXT = 1.0  # context line width
MS = 7.0          # marker size (pt), >= 8 px at 200 dpi

_THEME = THEMES["light"]


def theme() -> dict:
    return _THEME


def apply(name: str = "light") -> dict:
    """Activate a theme: sets matplotlib rcParams and returns its tokens."""
    global _THEME
    t = THEMES[name]
    _THEME = t
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": FONT_BASE,
        "axes.titlesize": FONT_BASE + 1,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": t["ink"],
        "axes.labelsize": FONT_BASE,
        "axes.labelcolor": t["ink2"],
        "axes.edgecolor": t["axis"],
        "axes.linewidth": 0.8,
        "axes.facecolor": t["surface"],
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": t["grid"],
        "grid.linewidth": 0.7,
        "xtick.color": t["ink2"],
        "ytick.color": t["ink2"],
        "xtick.labelsize": FONT_BASE - 0.5,
        "ytick.labelsize": FONT_BASE - 0.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "text.color": t["ink"],
        "figure.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
        "legend.frameon": False,
        "legend.fontsize": FONT_BASE - 0.5,
        "lines.linewidth": LW,
        "lines.solid_capstyle": "round",
        "lines.markersize": MS,
        "svg.fonttype": "path",
        "svg.hashsalt": "drone-figures",  # stable ids: regenerated SVGs diff cleanly
    })
    return t


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

def canonical(name: str) -> str:
    """Map approach / method names from any JSON to one canonical key."""
    n = name.strip().lower().replace("-", "_").replace(" ", "_")
    if "cnn" in n:
        return "mel_cnn"
    return n


def display(name: str) -> str:
    key = canonical(name)
    return DISPLAY.get(key, key)


def is_highlight(name: str) -> bool:
    return canonical(name) in APPROACH_SLOT


def color(name: str) -> str:
    """Fixed colour for an approach (grey if it is context)."""
    slot = APPROACH_SLOT.get(canonical(name))
    return _THEME["grey"] if slot is None else _THEME["slots"][slot]


# Context approaches have no hue. When one of them must stand out (e.g. it
# ranks top 4 in a ROC), it is drawn in dark grey with its own fixed dash
# pattern, so identity still never rests on colour alone.
CONTEXT_DASH = {
    "spectral_gate": (0, (6, 2)),
    "gtcc_lr": (0, (2, 1.6)),
    "cepstrum": (0, (6, 1.6, 1.6, 1.6)),
    "mfcc_mlp": (0, (3.5, 2)),
    "template": (0, (1, 1.4)),
    "spectrogram_template": (0, (8, 2, 1.6, 2, 1.6, 2)),
    "band_ratio": (0, (4, 1.5, 1, 1.5)),
}


def emphasis(name: str) -> tuple[str, object]:
    """(colour, linestyle) for an approach that must be told apart."""
    if is_highlight(name):
        return color(name), "-"
    return _THEME["ink2"], CONTEXT_DASH.get(canonical(name), (0, (5, 2)))


def zorder(name: str) -> int:
    return 4 if is_highlight(name) else 2


# ---------------------------------------------------------------------------
# Figure scaffolding
# ---------------------------------------------------------------------------

def wrap(fig, text: str, fontsize: float, frac: float = 0.96) -> str:
    """Wrap text to the figure width (DejaVu Sans averages ~0.55 em per char)."""
    import textwrap

    chars = int(fig.get_figwidth() * 72 * frac / (fontsize * 0.56))
    return "\n".join(textwrap.wrap(text, max(chars, 20)))


def header(fig, title: str, subtitle: str | None = None, top: float | None = None,
           left: float = 0.02) -> None:
    """Left-aligned figure title + subtitle (the takeaway), wrapped to width.

    Offsets are in points, so the header looks the same at any figure height.
    """
    h_pt = fig.get_figheight() * 72
    y = 1 - 10 / h_pt if top is None else top
    fig.text(left, y, title, fontsize=FONT_TITLE, fontweight="bold",
             color=_THEME["ink"], ha="left", va="top")
    if subtitle:
        fig.text(left, y - (FONT_TITLE * 1.55) / h_pt, wrap(fig, subtitle, FONT_SUB),
                 fontsize=FONT_SUB, color=_THEME["ink2"], ha="left", va="top",
                 linespacing=1.35)


def footnote(fig, text: str, left: float = 0.02, bottom: float | None = None) -> None:
    h_pt = fig.get_figheight() * 72
    fig.text(left, 5 / h_pt if bottom is None else bottom, wrap(fig, text, FONT_NOTE),
             fontsize=FONT_NOTE, color=_THEME["ink2"], ha="left", va="bottom",
             linespacing=1.3)


def stamp(fig, text: str) -> None:
    """Data-provenance stamp (fixture / synthetic). Travels with the figure."""
    fig.text(0.985, 0.985, text, fontsize=FONT_NOTE + 0.5, fontweight="bold",
             color=THEMES["light"]["slots"][7] if _THEME is THEMES["light"]
             else THEMES["dark"]["slots"][7],
             ha="right", va="top")


def save(fig, out_dir: pathlib.Path, name: str, theme_name: str) -> list[pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name if theme_name == "light" else f"{name}_dark"
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.svg"]
    fig.savefig(paths[0], dpi=DPI_PNG)
    fig.savefig(paths[1], metadata={"Date": None})  # no timestamp: deterministic SVG
    plt.close(fig)
    print(f"wrote {paths[0]} (+ .svg)")
    return paths


def style_axis(ax, grid_axis: str = "both") -> None:
    ax.grid(False)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True)


def chance_line(ax, y: float = 0.5, label: str | None = "chance", horizontal=True):
    t = _THEME
    if horizontal:
        ax.axhline(y, color=t["ink2"], lw=0.9, ls=(0, (3, 3)), zorder=1)
    else:
        ax.axvline(y, color=t["ink2"], lw=0.9, ls=(0, (3, 3)), zorder=1)
    return label


# ---------------------------------------------------------------------------
# Direct labels
# ---------------------------------------------------------------------------

def spread(values: list[float], min_gap: float, lo: float | None = None,
           hi: float | None = None) -> list[float]:
    """Nudge 1-D label positions apart by at least ``min_gap``, keeping order.

    Classic two-pass relaxation; returns new positions in the input order.
    """
    if not values:
        return []
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [values[i] for i in order]
    for _ in range(200):
        moved = False
        for k in range(1, len(pos)):
            if pos[k] - pos[k - 1] < min_gap - 1e-12:
                mid = (pos[k] + pos[k - 1]) / 2
                pos[k - 1] = mid - min_gap / 2
                pos[k] = mid + min_gap / 2
                moved = True
        if lo is not None and pos[0] < lo:
            shift = lo - pos[0]
            pos = [p + shift for p in pos]
        if hi is not None and pos[-1] > hi:
            shift = pos[-1] - hi
            pos = [p - shift for p in pos]
        if not moved:
            break
    out = [0.0] * len(values)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def end_labels(ax, items: list[tuple[str, float, float, str]], min_gap_pt: float = 10.0,
               dx_pt: float = 6.0, fontsize: float | None = None, bold_highlight=True):
    """Label line ends: items are (text, x, y, colour) in data coordinates.

    Labels are spread vertically in display space so they never collide, and a
    short leader joins a nudged label to its line end.
    """
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    trans = ax.transData
    inv = trans.inverted()
    px_per_pt = fig.dpi / 72.0
    ys_disp = [trans.transform((x, y))[1] for _, x, y, _ in items]
    bbox = ax.get_window_extent()
    new = spread(ys_disp, min_gap_pt * px_per_pt, lo=bbox.y0, hi=bbox.y1 + 4 * px_per_pt)
    for (text, x, y, col), yd, y0 in zip(items, new, ys_disp):
        xd = max(trans.transform((x, y))[0], bbox.x1) + dx_pt * px_per_pt
        xl, yl = inv.transform((xd, yd))
        hl = bold_highlight and col not in (_THEME["grey"], _THEME["context"])
        x0d = trans.transform((x, y))[0]
        moved = abs(yd - y0) > 2 or (xd - x0d) > dx_pt * px_per_pt * 2.5
        ax.annotate(text, xy=(x, y), xytext=(xl, yl), textcoords="data",
                    fontsize=fontsize or FONT_BASE - 0.5,
                    color=_THEME["ink"] if hl else _THEME["ink2"],
                    fontweight="bold" if hl else "normal",
                    va="center", ha="left", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8,
                                    shrinkA=0, shrinkB=2) if moved else None)


def point_labels(ax, items: list[tuple[str, float, float, str]], fontsize=None,
                 pad_pt: float = 6.0, segments=None, ring_pt: float = 0.0):
    """Direct labels for scatter points without collisions (greedy placement).

    Highlighted points are placed first. For each label, candidate positions
    around the point (right, left, above, below, diagonals) are tried at
    growing distances; the first one that overlaps no placed label, no data
    point and stays inside the axes wins. A hairline leader is drawn when the
    label ended up away from its point.
    """
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    fs = fontsize or FONT_BASE - 0.5
    px = fig.dpi / 72.0
    trans = ax.transData
    inv = trans.inverted()
    bb = ax.get_window_extent()
    pts = [tuple(trans.transform((x, y))) for _, x, y, _ in items]
    r_pt = (MS + 2) / 2 * px
    r_pt = max(r_pt, ring_pt / 2 * px)
    obstacles = [(x - r_pt, y - r_pt, x + r_pt, y + r_pt) for x, y in pts]
    # extra obstacles: data-space segments (CI whiskers, frontier lines)
    for (x0, y0), (x1, y1) in segments or []:
        a0 = trans.transform((x0, y0))
        a1 = trans.transform((x1, y1))
        obstacles.append((min(a0[0], a1[0]) - 2, min(a0[1], a1[1]) - 2,
                          max(a0[0], a1[0]) + 2, max(a0[1], a1[1]) + 2))
    placed: list[tuple[float, float, float, float]] = []
    hgt = fs * 1.2 * px
    order = sorted(range(len(items)),
                   key=lambda i: (items[i][3] in (_THEME["grey"], _THEME["context"]), i))

    def free(box):
        x0, y0, x1, y1 = box
        if x0 < bb.x0 or x1 > bb.x1 or y0 < bb.y0 or y1 > bb.y1:
            return False
        for o in placed + obstacles:
            if x0 < o[2] and x1 > o[0] and y0 < o[3] and y1 > o[1]:
                return False
        return True

    for i in order:
        text, x, y, col = items[i]
        cx, cy = pts[i]
        hl = col not in (_THEME["grey"], _THEME["context"])
        probe = ax.text(0, 0, text, fontsize=fs, fontweight="bold" if hl else "normal",
                        transform=None)
        w = probe.get_window_extent(renderer=fig.canvas.get_renderer()).width + 2
        probe.remove()
        choice = None
        import math as _m

        for dist in (1.0, 2.0, 3.2, 4.6, 6.2, 8.0, 10.5, 13.5, 17.0, 21.0):
            d = pad_pt * px * dist
            cands = [(cx + d, cy - hgt / 2), (cx - d - w, cy - hgt / 2)]
            for k in range(16):
                ang = _m.pi * 2 * k / 16
                ox, oy = cx + d * _m.cos(ang), cy + d * _m.sin(ang)
                lx = ox if _m.cos(ang) > 0.2 else (ox - w if _m.cos(ang) < -0.2 else ox - w / 2)
                ly = oy if _m.sin(ang) > 0.2 else (oy - hgt if _m.sin(ang) < -0.2 else oy - hgt / 2)
                cands.append((lx, ly))
            for lx, ly in cands:
                box = (lx, ly, lx + w, ly + hgt)
                if free(box):
                    choice = box
                    break
            if choice:
                break
        if choice is None:
            choice = (cx + pad_pt * px, cy - hgt / 2, cx + pad_pt * px + w, cy + hgt / 2)
        placed.append(choice)
        lx, ly = choice[0], (choice[1] + choice[3]) / 2
        tx, ty = inv.transform((lx, ly))
        # leader end: nearest point on the label box
        ex = min(max(cx, choice[0]), choice[2])
        ey = min(max(cy, choice[1]), choice[3])
        far = ((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5 > r_pt + pad_pt * px * 1.6
        hl = col not in (_THEME["grey"], _THEME["context"])
        if far:
            ax.annotate("", xy=(x, y), xytext=tuple(inv.transform((ex, ey))),
                        textcoords="data", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=_THEME["axis"], lw=0.7,
                                        shrinkA=1, shrinkB=r_pt / px))
        ax.text(tx, ty, text, fontsize=fs, ha="left", va="center",
                color=_THEME["ink"] if hl else _THEME["ink2"],
                fontweight="bold" if hl else "normal", clip_on=False, zorder=7)


def log_axis(ax, which: str = "x", unit: str = "") -> None:
    """Plain-number tick labels on a log axis (0.1, 1, 10 instead of 10^n)."""
    from matplotlib.ticker import FuncFormatter, LogLocator

    def fmt(v, _):
        if v <= 0:
            return ""
        return f"{v:g}{unit}"

    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(LogLocator(base=10))
    axis.set_major_formatter(FuncFormatter(fmt))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def swatch(ax, x, y, col, marker="o", size=None):
    ax.plot([x], [y], marker=marker, ms=size or MS - 1, color=col, ls="none",
            markeredgecolor=_THEME["surface"], markeredgewidth=1.2,
            transform=ax.transAxes, clip_on=False)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def num(x, default=float("nan")) -> float:
    try:
        return default if x is None else float(x)
    except (TypeError, ValueError):
        return default


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def load_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def seed_runs(results: pathlib.Path, stem: str) -> list[tuple[int | None, dict]]:
    """[(seed, doc)] from ``results/seeds/<stem>_s<N>.json`` (one file per
    training seed, as ``scripts/run_all_benchmarks.sh`` writes them), sorted by
    seed. Falls back to the single ``results/<stem>.json`` (seed from its
    run_meta) when the seeds folder holds no file for ``stem``."""
    import re

    runs = []
    folder = results / "seeds"
    if folder.is_dir():
        for p in folder.glob(f"{stem}_s*.json"):
            m = re.fullmatch(rf"{re.escape(stem)}_s(\d+)\.json", p.name)
            d = load_json(p) if m else None
            if isinstance(d, dict):
                runs.append((int(m.group(1)), d))
    if runs:
        return sorted(runs, key=lambda r: r[0])
    d = load_json(results / f"{stem}.json")
    if not isinstance(d, dict):
        return []
    s = num((d.get("run_meta") or {}).get("seed"))
    return [(int(s) if finite(s) else None, d)]


def seed_spread(values: Iterable) -> tuple[float, tuple[float, float] | None]:
    """(median, (min, max)) of the finite values over seeds; (nan, None) if none."""
    import statistics

    v = [x for x in (num(x) for x in values) if finite(x)]
    if not v:
        return float("nan"), None
    return statistics.median(v), (min(v), max(v))


def seed_list(seeds) -> str:
    """'1-5' for three or more contiguous seeds, else '1, 3'."""
    s = sorted(x for x in seeds if x is not None)
    if len(s) > 2 and s == list(range(s[0], s[-1] + 1)):
        return f"{s[0]}-{s[-1]}"
    return ", ".join(str(x) for x in s) or "?"


def is_fixture(*docs) -> bool:
    return any(isinstance(d, dict) and d.get("_fixture") for d in docs)


def get_ci(row: dict | None, key: str, block: str | None = None,
           metric: str | None = None) -> tuple[float, float] | None:
    """Read a confidence interval for ``key`` if the producer emitted one.

    Accepts the shapes another agent may add: ``<key>_ci: [lo, hi]``,
    ``<key>_ci: {"lo"/"low"/"lower": .., "hi"/"high"/"upper": ..}`` or the
    flat pair ``<key>_lo`` / ``<key>_hi``. With ``block`` it also reads the
    drone-bench schema v2 shape ``row[block][metric] = {"lo", "hi"}`` (e.g.
    ``block="ci", metric="recall"``; ``metric`` defaults to ``key``). Returns
    ``None`` when absent, so every plot degrades gracefully to point estimates.
    """
    if not isinstance(row, dict):
        return None
    v = row.get(f"{key}_ci")
    if v is None and block and isinstance(row.get(block), dict):
        v = row[block].get(metric or key)
    lo = hi = None
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        lo, hi = v[0], v[1]
    elif isinstance(v, dict):
        lo = next((v[k] for k in ("lo", "low", "lower") if k in v), None)
        hi = next((v[k] for k in ("hi", "high", "upper") if k in v), None)
    else:
        lo, hi = row.get(f"{key}_lo"), row.get(f"{key}_hi")
    lo, hi = num(lo), num(hi)
    if finite(lo) and finite(hi):
        return (min(lo, hi), max(lo, hi))
    return None


def roc_auc_from_scores(s, y) -> float:
    """Mann-Whitney ROC-AUC with tie handling (numpy)."""
    import numpy as np

    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score_arrays(scores: Iterable[dict]):
    """``(s, y, g)`` numpy arrays from per-clip ``{"s", "y", "g"}`` dicts.

    ``g`` is the clip's recording-group index (drone-bench and heldoutdas write
    it); it is ``None`` when any clip lacks one, so callers fall back to a
    clip-level bootstrap and say so."""
    import numpy as np

    rows = [p for p in scores or [] if isinstance(p, dict)]
    s = np.array([num(p.get("s")) for p in rows], dtype=float)
    y = np.array([int(p.get("y", 0)) for p in rows], dtype=int)
    has_g = bool(rows) and all(isinstance(p.get("g"), int) and not isinstance(p.get("g"), bool)
                               for p in rows)
    g = np.array([p["g"] for p in rows], dtype=int) if has_g else None
    return s, y, g


def group_bootstrap(s, y, g, stat, n_boot: int = 1000, seed: int = 11):
    """Cluster bootstrap of ``stat(s, y)``, mirroring drone-bench's
    ``rigor::bootstrap_cis_grouped``: whole groups are resampled with
    replacement within each class (a group's class is the label of its first
    clip). ``g=None`` makes every clip its own group, i.e. the clip-level
    stratified bootstrap. Deterministic for a fixed ``seed``. Returns an array
    with one ``stat`` value (scalar or vector) per resample."""
    import numpy as np

    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=int)
    g = np.arange(len(s)) if g is None else np.asarray(g)
    order = np.argsort(g, kind="mergesort")
    _, starts = np.unique(g[order], return_index=True)
    members = np.split(order, starts[1:]) if len(order) else []
    by_class = [[m for m in members if y[m[0]] == c] for c in (0, 1)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = [by_class[c][k] for c in (0, 1) if by_class[c]
               for k in rng.integers(0, len(by_class[c]), len(by_class[c]))]
        i = np.concatenate(idx) if idx else np.array([], dtype=int)
        draws.append(stat(s[i], y[i]))
    return np.array(draws)


def n_groups(g) -> int | None:
    import numpy as np

    return None if g is None else int(len(np.unique(g)))


def bootstrap_auc_ci(scores: Iterable[dict], n_boot: int = 400, seed: int = 7,
                     level: float = 0.95) -> tuple[float, float] | None:
    """Bootstrap CI of ROC-AUC from per-clip ``{"s", "y"[, "g"]}`` pairs:
    resamples recording groups when every clip carries ``g``, clips otherwise."""
    import numpy as np

    s, y, g = score_arrays(scores)
    if len(s) < 10 or (y == 1).sum() < 3 or (y == 0).sum() < 3:
        return None
    aucs = group_bootstrap(s, y, g, roc_auc_from_scores, n_boot, seed)
    aucs = aucs[np.isfinite(aucs)]
    if not len(aucs):
        return None
    a = (1 - level) / 2
    return float(np.quantile(aucs, a)), float(np.quantile(aucs, 1 - a))


def ci_or_bootstrap(row: dict, key: str = "roc_auc") -> tuple[float, float] | None:
    """CI for ``key``: the producer's own interval first (drone-bench resamples
    whole recordings, the right unit), else a bootstrap of the per-clip scores
    (by recording group when the scores carry ``g``)."""
    ci = get_ci(row, key, "ci")
    if ci is None and key == "roc_auc" and row.get("scores"):
        ci = bootstrap_auc_ci(row["scores"])
    return ci


UNIT_TEXT = {"recording": "recordings", "recording-group": "recording groups",
             "clip": "clips"}


def ci_desc(row: dict | None, block: str = "ci") -> str | None:
    """'95% CI, bootstrap over 179 recording groups (1000 resamples)' from a
    drone-bench ``ci`` block, or None when the row carries no CI metadata."""
    c = row.get(block) if isinstance(row, dict) else None
    if not isinstance(c, dict) or "unit" not in c:
        return None
    lvl = num(c.get("level"), 0.95)
    n = c.get("n_units")
    unit = UNIT_TEXT.get(str(c["unit"]), str(c["unit"]))
    over = f"{int(n)} {unit}" if finite(num(n)) else unit
    boot = f" ({int(c['n_boot'])} resamples)" if finite(num(c.get("n_boot"))) else ""
    return f"{lvl:.0%} CI, bootstrap over {over}{boot}"


def ci_unit(row: dict | None, block: str = "ci") -> str | None:
    c = row.get(block) if isinstance(row, dict) else None
    return str(c["unit"]) if isinstance(c, dict) and "unit" in c else None


# ---------------------------------------------------------------------------
# Common CLI
# ---------------------------------------------------------------------------

def cli(description: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--results", type=pathlib.Path, default=DEFAULT_RESULTS,
                   help="directory holding the result JSON (default benchmarks/results)")
    p.add_argument("--out", type=pathlib.Path, default=DEFAULT_PLOTS,
                   help="output directory for PNG + SVG (default benchmarks/plots)")
    p.add_argument("--theme", choices=["light", "dark", "both"], default="light")
    p.add_argument("--stamp", default=None,
                   help="provenance stamp drawn on every figure, e.g. 'SYNTHETIC DATA'")
    return p.parse_args()


def themes(arg: str) -> list[str]:
    return ["light", "dark"] if arg == "both" else [arg]
