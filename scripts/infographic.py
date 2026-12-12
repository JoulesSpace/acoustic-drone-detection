#!/usr/bin/env python3
"""Generate the acoustic-drone-detection signal-chain infographic.

A single data-dense, scientifically-correct figure tracing the physics from a
spinning rotor to an edge alert. Nine panels, the honest-evaluation strip and
the pipeline strip:

  1 acoustic source     2 pressure wave p(t)   3 propagation & range
  4 sampling (Nyquist)  5 ADC quantization     6 STFT blade-pass comb
  7 hardware tiers       8 lossy compression    9 real-time budget
  10 the honest test (in-distribution vs held-out DroneAudioSet), read from
     benchmarks/results (heldoutdas.json); empty until that file exists
  + the detection pipeline strip

Every number is this project's real measurement (DADS blade-pass f0 ~230 Hz,
ROC-AUC robust to 4-bit, ~26 us/frame on edge, 90-2400x real-time).

Pure matplotlib + numpy (both in the `plot` container), styled by the shared
benchmarks/style.py. Deterministic. Output (PNG + SVG, --theme light/dark/both):
`assets/signal_chain.png`. Regenerate with:
    docker compose run --rm --entrypoint python plot scripts/infographic.py
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "benchmarks"))
import style as S  # noqa: E402  (shared visual language with the benchmark plots)

# ---- shared constants (this project's real parameters) --------------------
FS = 16_000          # Hz, working sample rate
FRAME = 1024         # samples / analysis frame
F0 = 120.0           # Hz, illustrative blade-pass fundamental
C_SOUND = 343.0      # m/s @ 20 °C

# Colour roles are bound from the active theme in `bind_theme()`:
#   INK / INK2  text inks         SIGNAL  the acoustic signal (slot 1, blue)
#   MARK        annotations, harmonics, limits (slot 2, orange)
#   GOOD        "works" regions (slot 3, aqua)      GRID / PANEL  chrome
INK = INK2 = SIGNAL = MARK = GOOD = GRID = PANEL = SURFACE = ""
ACCENT = WARN = ""  # kept as aliases of SIGNAL / MARK for the panel code


def bind_theme(name: str) -> None:
    global INK, INK2, SIGNAL, MARK, GOOD, GRID, PANEL, SURFACE, ACCENT, WARN
    t = S.apply(name)
    INK, INK2, GRID, SURFACE = t["ink"], t["ink2"], t["grid"], t["surface"]
    SIGNAL, MARK, GOOD = t["slots"][0], t["slots"][1], t["slots"][2]
    PANEL = "#f4f4f4" if name == "light" else "#232323"
    ACCENT, WARN = SIGNAL, MARK
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.grid": False,
        "axes.spines.left": False,
        "axes.edgecolor": t["axis"],
    })


def drone_signal(t, f0=F0, harmonics=6, am_hz=8.0):
    """Quasi-periodic multirotor pressure signal: harmonic stack + rotor AM."""
    am = 1.0 + 0.22 * np.sin(2 * np.pi * am_hz * t)
    s = np.zeros_like(t)
    for h in range(1, harmonics + 1):
        s += (1.0 / h) * np.sin(2 * np.pi * f0 * h * t)
    return am * s / 1.7


# ===========================================================================
def panel_rotor(ax):
    ax.set_title("1 · acoustic source", loc="left")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    # wavefronts (spherical radiation)
    for r in (1.2, 2.2, 3.2, 4.2):
        ax.add_patch(Circle((5, 5.4), r, fill=False, ec=ACCENT, lw=0.7, alpha=0.45))
    # quadrotor: body + 4 arms + rotors
    ax.plot([3.2, 6.8], [3.6, 7.2], color=INK, lw=2, zorder=3)
    ax.plot([3.2, 6.8], [7.2, 3.6], color=INK, lw=2, zorder=3)
    for (x, y) in [(3.2, 3.6), (6.8, 3.6), (3.2, 7.2), (6.8, 7.2)]:
        ax.add_patch(Circle((x, y), 0.95, fill=False, ec=INK, lw=1.6, zorder=4))
        ax.add_patch(Circle((x, y), 0.08, color=INK, zorder=5))
        # blade
        ax.plot([x - 0.8, x + 0.8], [y, y], color=WARN, lw=2.2, zorder=4)
    ax.add_patch(FancyBboxPatch((4.4, 4.6), 1.2, 1.2, boxstyle="round,pad=0.05",
                                fc=PANEL, ec=INK, lw=1.4, zorder=4))
    ax.text(5, 1.7,
            "rotor RPM × blades → blade-pass $f_0$\n"
            "$f_0 \\approx$ 100-250 Hz   (DADS drones ≈ 230 Hz)\n"
            "radiates at $c$ = 343 m/s,  $\\lambda=c/f$",
            ha="center", va="center", fontsize=8)


def panel_wave(ax):
    ax.set_title("2 · pressure wave  $p(t)$", loc="left")
    t = np.linspace(0, 0.04, 2000)
    ax.plot(t * 1000, drone_signal(t), color=ACCENT, lw=1.3)
    T = 1000.0 / F0
    ax.annotate("", xy=(T, 1.18), xytext=(0, 1.18),
                arrowprops=dict(arrowstyle="<->", color=WARN, lw=1.2))
    ax.text(T / 2, 1.34, f"$T=1/f_0$ = {T:.1f} ms", color=WARN, ha="center", fontsize=8)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("pressure")
    ax.set_ylim(-1.5, 1.6)
    ax.set_yticks([])
    ax.grid(True, color=GRID, lw=0.5)
    ax.text(0.5, -1.32, "quasi-periodic: harmonic stack + slow rotor AM",
            fontsize=7.5, color=INK)


def panel_sampling(ax):
    ax.set_title("4 · sampling  ($f_s$ = 16 kHz, Nyquist 8 kHz)", loc="left")
    t = np.linspace(0, 0.01, 1500)
    ax.plot(t * 1000, drone_signal(t), color=ACCENT, lw=1.0, alpha=0.55)
    # sample dots at fs (decimated visually for clarity ~ every 1/4 ms)
    ts = np.arange(0, 0.01, 1.0 / 4000)
    ax.plot(ts * 1000, drone_signal(ts), "o", color=INK, ms=3.2)
    ax.vlines(ts * 1000, 0, drone_signal(ts), color=INK, lw=0.5, alpha=0.4)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("amplitude")
    ax.set_yticks([])
    ax.grid(True, color=GRID, lw=0.5)
    ax.text(0.0, -1.5,
            "$\\Delta t = 62.5\\,\\mu s$ · capture > $2f_{max}$ or it aliases",
            fontsize=7.5)
    ax.set_ylim(-1.7, 1.3)


def panel_adc(ax):
    ax.set_title("5 · ADC quantization", loc="left")
    t = np.linspace(0, 1, 500)
    sig = 0.9 * np.sin(2 * np.pi * 1.5 * t)
    ax.plot(t, sig, color=ACCENT, lw=1.0, alpha=0.6, label="analog")
    for bits, col, a in [(3, INK, 1.0)]:
        levels = 2 ** bits
        q = np.round((sig + 1) / 2 * (levels - 1)) / (levels - 1) * 2 - 1
        ax.step(t, q, where="mid", color=col, lw=1.3, alpha=a, label=f"{bits}-bit")
    # level grid
    for lv in np.linspace(-1, 1, 2 ** 3):
        ax.axhline(lv, color=GRID, lw=0.5)
    ax.set_xlabel("time")
    ax.set_ylabel("code")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.text(0.0, -1.62,
            "step $q=2^{-(N-1)}$ · SQNR ≈ 6.02$N$+1.76 dB\n"
            "4/8/16/24-bit ≈ 26/50/98/146 dB · ROC-AUC holds to 4-bit",
            fontsize=7.5)
    ax.set_ylim(-1.75, 1.2)


def panel_spectrum(ax):
    ax.set_title("6 · STFT magnitude - blade-pass comb", loc="left")
    n = FRAME
    t = np.arange(n) / FS
    x = drone_signal(t) * np.hanning(n)
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(n, 1.0 / FS)
    ax.plot(freqs, spec / spec.max(), color=ACCENT, lw=1.0)
    for h in range(1, 8):
        fx = F0 * h
        if fx < freqs[-1]:
            ax.axvline(fx, color=WARN, lw=0.7, ls=":", alpha=0.7)
    ax.axvspan(100, 4000, color=GOOD, alpha=0.10)
    ax.set_xlim(0, 4200)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("|X| (norm)")
    ax.set_yticks([])
    ax.grid(True, color=GRID, lw=0.5)
    ax.text(0.97, 0.93,
            "frame 1024 @16 kHz = 64 ms · 15.6 Hz/bin\nHann · band 100-4000 Hz",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.0)


def _box(ax, x, y, w, h, text, fc, ec=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec=ec or INK, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6)


def panel_hardware(ax):
    ax.set_title("7 · hardware tiers (real numbers)", loc="left")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    _box(ax, 0.3, 6.6, 9.4, 2.6,
         "TINY-EDGE · esp32-C3/C6 (riscv32imc)\n"
         "drone-edge no_std · ~17-27 KB flash · ~0 static RAM\n"
         "~26 µs/frame · band-ratio / HPS / spectral-gate", PANEL, GOOD)
    _box(ax, 0.3, 3.7, 9.4, 2.6,
         "BALANCED · phone / Raspberry Pi\n"
         "MFCC+logistic, GTCC, cepstrum, envelope\n"
         "90-2400× real-time", PANEL, ACCENT)
    _box(ax, 0.3, 0.8, 9.4, 2.6,
         "MAX-ACCURACY · server\n"
         "feature-fusion / ensemble\n"
         "best in-dist; check its held-out" + chr(10) +
         "numbers before trusting a threshold", PANEL, WARN)


def pipeline_strip(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.5, 9.0, "detection pipeline", fontsize=9.5, fontweight="bold")
    stages = [
        ("mic\n16 kHz", PANEL),
        ("frame 1024\n+ Hann", PANEL),
        ("real FFT\n(microfft)", PANEL),
        ("features\nMFCC·HPS·spectral", PANEL),
        ("classifier\nlogistic / ensemble", PANEL),
        ("EMA + hold\nthreshold", PANEL),
        ("⚠ ALERT", PANEL),
    ]
    x = 1.0
    w = 12.6
    gap = 1.6
    for i, (txt, fc) in enumerate(stages):
        _box(ax, x, 2.2, w, 4.2, txt, fc)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + w, 4.3), (x + w + gap, 4.3),
                                         arrowstyle="-|>", mutation_scale=11,
                                         color=INK, lw=1.3))
        x += w + gap
    ax.text(0.5, 0.4,
            "frame-synchronous, no_std-portable · ~0.5 s window + hold latency · "
            "deterministic, GPU-free",
            fontsize=7.6)


def panel_propagation(ax):
    ax.set_title("3 · propagation & range", loc="left")
    r = np.linspace(1, 400, 500)
    sl0 = 75.0                              # source level (dB SPL @ 1 m), small quad
    spl = sl0 - 20 * np.log10(r)            # spherical spreading: -6 dB per 2× range
    floor = 35.0                            # quiet ambient noise floor (dB)
    r_det = 10 ** ((sl0 - floor) / 20)      # geometric limit; docs/detection-range.md adds the detector margin
    ax.axvspan(1, r_det, color=GOOD, alpha=0.10)
    ax.plot(r, spl, color=ACCENT, lw=1.5)
    ax.axhline(floor, color=WARN, lw=1.0, ls="--")
    ax.axvline(r_det, color=GOOD, lw=1.0, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1, 400)
    ax.set_ylim(floor - 12, sl0 + 5)
    ax.set_xlabel("range  r (m)")
    ax.set_ylabel("SPL (dB)")
    ax.grid(True, which="both", color=GRID, lw=0.5)
    ax.text(1.15, floor + 1.8, "noise floor", color=WARN, fontsize=7)
    ax.text(r_det / 1.12, sl0 - 6, f"~{r_det:.0f} m: spreading" + chr(10) + "alone; with detector" + chr(10) + "margin ~25-50 m", color=GOOD, fontsize=7, ha="right")
    S.log_axis(ax, "x")
    ax.text(0.0, -0.27,
            "$I\\propto 1/r^2$ → −6 dB per 2× range · "
            "air absorbs highs → far drone low-passed",
            transform=ax.transAxes, fontsize=7.3)


def panel_compression(ax):
    ax.set_title("8 · lossy compression", loc="left")
    hf = np.array([F0 * k for k in range(1, 8)])
    ha = np.array([1.0 / k for k in range(1, 8)])
    ax.axhspan(0.55, 1.15, color=GRID, alpha=0.45)
    ax.vlines(hf, 1.25, 1.25 + ha * 0.80, color=ACCENT, lw=2.6)      # PCM: full comb
    keep = hf <= 600                                                  # codec trims highs
    a2 = np.where(keep, ha * 0.80, ha * 0.18)
    ax.vlines(hf, 0.05, 0.05 + a2 * 0.80, color=WARN, lw=2.6)
    ax.set_xlim(0, 1700)
    ax.set_ylim(0, 2.35)
    ax.set_yticks([])
    ax.set_xlabel("frequency (Hz)")
    ax.text(820, 1.92, "PCM / WAV - lossless,\nfull comb kept", color=ACCENT,
            fontsize=7.3, va="center")
    ax.text(820, 0.82, "mp3 / opus - perceptual\nmasking trims weak highs",
            color=WARN, fontsize=7.3, va="center")
    ax.text(0.0, -0.20, "high harmonics & BPF cues degrade → prefer lossless at the edge",
            transform=ax.transAxes, fontsize=7.3)


def panel_realtime(ax):
    ax.set_title("9 · real-time budget", loc="left")
    ax.set_xlim(0, 74)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((2, 5.6), 64, 1.9, boxstyle="round,pad=0.02",
                                fc=PANEL, ec=INK, lw=1.2))
    ax.add_patch(FancyBboxPatch((2, 5.6), 1.0, 1.9, boxstyle="round,pad=0.02",
                                fc=GOOD, ec="none"))
    ax.annotate("compute ≪ 1 ms", xy=(3.0, 6.6), xytext=(12, 8.7),
                fontsize=7.4, color=GOOD,
                arrowprops=dict(arrowstyle="->", color=GOOD, lw=1.0))
    ax.text(67, 6.55, "64 ms\nframe", fontsize=7.3, fontweight="bold", va="center")
    ax.text(2, 4.0, "frame = $N/f_s$ = 1024/16000 = 64 ms", fontsize=7.8)
    ax.text(2, 2.7, "→ 90-2400× real-time headroom · GPU-free, deterministic",
            fontsize=7.8, color=GOOD)
    ax.text(2, 1.3, "end-to-end alert latency ≈ window + hold ≈ 0.5 s",
            fontsize=7.8, color=ACCENT)


def honest_rows(results: pathlib.Path):
    """Rows for the honest strip from the ``heldoutdas`` runs (+ cnn, and a
    local ``xeval.json`` when one exists).

    DroneAudioSet values are the median over the training seeds in
    ``results/seeds/`` (single ``heldoutdas.json`` / ``cnn.json`` otherwise).
    Each row: (name, in-dist AUC, local cross-dataset AUC, DroneAudioSet AUC,
    recall at 0.5, false-alarm rate at 0.5, AUC range over seeds or None).
    Returns (rows, source, number of seeds). No result file means no rows: the
    strip then says how to produce them instead of showing numbers.
    """
    xe = S.load_json(results / "xeval.json") or {}
    das_runs = [d for _, d in S.seed_runs(results, "heldoutdas")
                if isinstance(d, dict) and d.get("approaches")]
    cnn_runs = [d for _, d in S.seed_runs(results, "cnn")
                if isinstance(d, dict) and d.get("heldoutdas")]
    if not das_runs:
        return [], "no heldoutdas.json yet (run the heldoutdas bin)", 0
    xmap = {S.canonical(a["approach"]): a
            for a in (xe.get("experiment_a_cross_dataset", []) if isinstance(xe, dict) else [])}
    # In-distribution AUC: the local xeval run when present, else the main
    # drone-bench result for the approach (same DADS test split as the README).
    main = {}
    for p in sorted(results.glob("*.json")):
        d = S.load_json(p)
        if isinstance(d, dict) and "approach" in d and "roc_auc" in d and "run_meta" in d:
            main[S.canonical(d["approach"])] = d.get("roc_auc")
    per: dict[str, list[dict]] = {}
    for d in das_runs:
        for a in d["approaches"]:
            per.setdefault(S.canonical(a["approach"]), []).append(a)
    multi = len(das_runs) > 1
    rows = []
    for k, runs in per.items():
        x = xmap.get(k, {})
        ind = x.get("indist_roc_auc", main.get(k))
        auc, rng = S.seed_spread(a.get("roc_auc") for a in runs)
        rec, _ = S.seed_spread(a.get("recall_fixed") for a in runs)
        fa, _ = S.seed_spread(a.get("fpr_fixed") for a in runs)
        rows.append((k, ind, x.get("cross_roc_auc"), auc, rec, fa, rng if multi else None))
    rows.sort(key=lambda r: -S.num(r[3], 0))
    rows = rows[:3]
    if cnn_runs:
        hd = [d["heldoutdas"] for d in cnn_runs]
        ind, _ = S.seed_spread((d.get("in_distribution") or {}).get("roc_auc") for d in cnn_runs)
        auc, rng = S.seed_spread(d.get("roc_auc") for d in hd)
        rec, _ = S.seed_spread(d.get("recall_fixed") for d in hd)
        fa, _ = S.seed_spread(d.get("fpr_fixed") for d in hd)
        rows.append(("mel_cnn", ind, None, auc, rec, fa, rng if len(hd) > 1 else None))
    n_seeds = len(das_runs)
    if S.is_fixture(xe, *das_runs, *cnn_runs):
        return rows, "FIXTURE DATA - NOT A RESULT", n_seeds
    return rows, "this repo's benchmarks/results", n_seeds


def honest_strip(ax, rows, source, n_seeds=1):
    """The core message in one row: in-distribution vs what survives on held-out data."""
    t = S.theme()
    ax.set_title("10 · the honest test: DroneAudioSet, held out on both classes", loc="left")
    if not rows:
        ax.axis("off")
        ax.text(0.0, 0.5, f"{source}. DroneAudioSet is near-field and indoors, so it does "
                "not replace a test on many different drone models.",
                transform=ax.transAxes, fontsize=8, color=INK2, va="center")
        return
    n = len(rows)
    ys = list(range(n))[::-1]
    for y, (name, ind, xe, un, rec, fa, rng) in zip(ys, rows):
        col = S.color(name)
        ind, xe, un = S.num(ind), S.num(xe), S.num(un)
        if S.finite(ind) and S.finite(un):
            ax.plot([un, ind], [y, y], color=t["context"], lw=5, solid_capstyle="round", zorder=1)
        if S.finite(ind):  # large ring on top, so a coinciding held-out dot stays visible
            ax.plot(ind, y, "o", ms=12, mfc="none", mec=col, mew=1.6, zorder=5)
        if S.finite(xe):
            ax.plot(xe, y, "s", ms=5.5, color=col, mec=SURFACE, mew=1.0, alpha=0.8, zorder=3)
        if rng:  # range over training seeds
            ax.plot(list(rng), [y, y], color=col, lw=1.4, zorder=2)
        if S.finite(un):
            ax.plot(un, y, "o", ms=9, color=col, mec=SURFACE, mew=1.3, zorder=4)
            lo = min([v for v in (un, ind, xe) if S.finite(v)] + ([rng[0]] if rng else []))
            ax.text(lo - 0.025, y, f"{un:.2f}", ha="right", va="center", fontsize=8,
                    fontweight="bold", color=INK)
        rec, fa = S.num(rec), S.num(fa)
        label = ""
        if S.finite(rec):
            label = f"{rec:.0%} caught" if n_seeds < 2 else f"median {rec:.0%} caught"
            label += f" at {fa:.0%} false alarms" if S.finite(fa) else " (false alarms n/a)"
        ax.text(1.06, y, label, ha="left", va="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=0)
    ax.text(0.505, -0.75, "chance", fontsize=7, color=INK2, va="bottom")
    ax.set_yticks(ys, [S.display(r[0]) for r in rows])
    for lab in ax.get_yticklabels():
        lab.set_color(INK)
        lab.set_fontweight("bold")
    ax.set_xlim(0.2, 1.4)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(-0.8, n - 0.4)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    keys = []
    if any(S.finite(S.num(r[1])) for r in rows):
        keys.append("hollow = in-distribution (DADS)")
    if any(S.finite(S.num(r[2])) for r in rows):
        keys.append("square = local cross-dataset")
    if n_seeds > 1:
        keys.append(f"filled = DroneAudioSet, held out: median of {n_seeds} training seeds, line = range")
    else:
        keys.append("filled = DroneAudioSet, held out")
    ax.set_xlabel("ROC-AUC    (" + "   ·   ".join(keys) + ")", color=INK2)
    ax.text(1.0, 1.02, f"source: {source}", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=7, color=INK2)


def main() -> int:
    p = argparse.ArgumentParser(description="Render the signal-chain infographic.")
    p.add_argument("--out", type=pathlib.Path, default=REPO / "assets",
                   help="output directory (default assets/)")
    p.add_argument("--results", type=pathlib.Path, default=REPO / "benchmarks" / "results",
                   help="result JSON for the honest strip (heldoutdas.json, xeval.json, cnn.json)")
    p.add_argument("--theme", choices=["light", "dark", "both"], default="light")
    a = p.parse_args()
    for th in S.themes(a.theme):
        render(a.out, a.results, th)
    return 0


def render(out_dir: pathlib.Path, results: pathlib.Path, theme_name: str) -> None:
    bind_theme(theme_name)
    os.makedirs(out_dir, exist_ok=True)
    fig = plt.figure(figsize=(13.5, 18.0))
    gs = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1, 0.62, 0.42], hspace=0.62,
                          wspace=0.22, left=0.075, right=0.985, top=0.925, bottom=0.03)
    S.header(fig, "Acoustic drone detection: signal chain, physics and the honest number",
             "rotor → pressure wave → propagation → sampling → ADC → STFT → detection → "
             "edge alert. Parameters are this project's real measurements.", left=0.045)

    panel_rotor(fig.add_subplot(gs[0, 0]))
    panel_wave(fig.add_subplot(gs[0, 1]))
    panel_propagation(fig.add_subplot(gs[0, 2]))
    panel_sampling(fig.add_subplot(gs[1, 0]))
    panel_adc(fig.add_subplot(gs[1, 1]))
    panel_spectrum(fig.add_subplot(gs[1, 2]))
    panel_hardware(fig.add_subplot(gs[2, 0]))
    panel_compression(fig.add_subplot(gs[2, 1]))
    panel_realtime(fig.add_subplot(gs[2, 2]))
    rows, source, n_seeds = honest_rows(results)
    sub = gs[3, :].subgridspec(1, 2, width_ratios=[0.07, 0.93], wspace=0.0)
    honest_strip(fig.add_subplot(sub[0, 1]), rows, source, n_seeds)
    pipeline_strip(fig.add_subplot(gs[4, :]))

    stem = "signal_chain" if theme_name == "light" else "signal_chain_dark"
    for ext in ("png", "svg"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=150 if ext == "png" else None,
                    metadata={"Date": None} if ext == "svg" else None)
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
