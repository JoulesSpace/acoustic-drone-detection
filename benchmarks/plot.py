#!/usr/bin/env python3
"""Render every benchmark figure (the ``plot`` compose service entrypoint).

Reads the result JSON in ``benchmarks/results/`` and writes PNG + SVG into
``benchmarks/plots/``. Each figure is skipped (with a message) when its input
is missing, so a partial result set still renders what it can.

From the per-approach ``<approach>.json`` files of ``drone-bench``:

  * det           - detection error tradeoff: miss rate vs false-alarm rate,
                    both log, top 4 by miss rate at 1% false alarms, with their
                    ROC-AUC and CI in the key
  * calibration   - reliability diagrams (in-distribution) and Brier score
                    in-distribution vs held-out DroneAudioSet

ROC, PR, ROC small multiples, a metric bar chart and cost vs F1 used to be
rendered too. They were dropped: on this split every ROC curve hugs the corner
(the DET spreads the same curves out), the classes are balanced so PR adds
nothing over ROC, the bar chart repeated the README table without the held-out
column, and cost vs oracle-threshold F1 is a weaker copy of ``pareto``.

and, via the sibling modules (same style, same colours):

  * honest_gap         (honest.py)     in-dist vs cross-dataset vs held-out DroneAudioSet
  * pareto             (pareto.py)     speed vs accuracy frontier + tiers
  * robustness_roc     (robustness.py) ROC-AUC vs noise SNR
  * ratesweep          (ratesweep.py)  metric vs sample rate and bit depth

Usage: ``docker compose run --rm plot [--results DIR] [--out DIR]
[--theme light|dark|both] [--stamp TEXT]``. Pure matplotlib (+ its numpy).
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import style as S  # noqa: E402

TOP_N = 4


def load_results(results: pathlib.Path) -> list[dict]:
    out = []
    for path in sorted(results.glob("*.json")):
        data = S.load_json(path)
        if isinstance(data, dict) and "approach" in data and "roc" in data:
            out.append(data)
    return out


def _stamp(fig, stamp):
    if stamp:
        S.stamp(fig, stamp)


def _auc(r, key="roc_auc"):
    return S.num(r.get(key), -1.0)


def _ci_text(ci):
    return f"  [{ci[0]:.3f}-{ci[1]:.3f}]" if ci else ""


# ---------------------------------------------------------------------------
# DET: miss rate vs false-alarm rate, both on log axes. Where every good ROC
# curve hugs TPR = 1, the DET plot turns "0.998 vs 0.990" into "0.2% vs 1% of
# drones missed", which is the difference an alarm operator actually feels.

DET_FA = (0.01, 0.05)  # operating points marked on the plot and in the key
DET_BOOT = 1000


def _split_scores(r):
    import numpy as np

    pairs = [(S.num(p.get("s")), int(p.get("y", 0))) for p in r.get("scores") or []
             if isinstance(p, dict)]
    s = np.array([p[0] for p in pairs], dtype=float)
    y = np.array([p[1] for p in pairs], dtype=int)
    return s[y == 1], s[y == 0]


def _det_curve(pos, neg):
    """Full DET curve: (false-alarm rate, miss rate) over every threshold."""
    import numpy as np

    thr = np.unique(np.concatenate([pos, neg]))[::-1]
    neg_s, pos_s = np.sort(neg), np.sort(pos)
    fa = (len(neg_s) - np.searchsorted(neg_s, thr, side="right")) / len(neg_s)
    miss = np.searchsorted(pos_s, thr, side="right") / len(pos_s)
    return np.concatenate([[0.0], fa]), np.concatenate([[1.0], miss])


def _miss_at(pos, neg, fa_targets):
    """Miss rate at the strictest threshold whose false-alarm rate <= target."""
    import numpy as np

    neg_d = np.sort(neg)[::-1]
    pos_s = np.sort(pos)
    out = []
    for f in fa_targets:
        k = int(np.floor(f * len(neg_d)))  # at most k negatives may score above thr
        thr = neg_d[k] if k < len(neg_d) else -np.inf
        out.append(np.searchsorted(pos_s, thr, side="right") / len(pos_s))
    return np.array(out)


def _miss_boot(s, y, g, fa_targets, seed=11):
    """95% percentile band of the miss rate at each target: whole recording
    groups resampled within each class when ``g`` is known, clips otherwise."""
    import numpy as np

    draws = S.group_bootstrap(s, y, g, lambda a, b: _miss_at(a[b == 1], a[b == 0], fa_targets),
                              DET_BOOT, seed)
    return np.quantile(draws, 0.025, axis=0), np.quantile(draws, 0.975, axis=0)


def plot_det(results, out, th, stamp):
    import numpy as np

    rows, sgy = [], {}
    for r in results:
        pos, neg = _split_scores(r)
        if len(pos) >= 10 and len(neg) >= 10:
            rows.append((r, pos, neg, _miss_at(pos, neg, DET_FA)))
            sgy[id(r)] = S.score_arrays(r.get("scores"))
    if not rows:
        print("det: no per-clip scores in the result JSON - skipped")
        return False
    t = S.apply(th)
    # Rank by miss rate at 1% false alarms, then at 5%, then by AUC.
    rows.sort(key=lambda q: (q[3][0], q[3][1], -_auc(q[0])))
    n_pos = max(len(q[1]) for q in rows)
    n_neg = max(len(q[2]) for q in rows)
    fx, fy = 0.5 / n_neg, 0.5 / n_pos  # zero rates are drawn on these floors
    top = rows[:TOP_N]
    boots = {id(q[0]): _miss_boot(*sgy[id(q[0])], DET_FA) for q in top}
    grouped = all(sgy[id(q[0])][2] is not None for q in top)
    n_grp = S.n_groups(sgy[id(top[0][0])][2])

    fig = plt.figure(figsize=(9.0, 5.8))
    ax = fig.add_axes([0.085, 0.15, 0.6, 0.66])
    # Below one clip the rate is not measurable: shade that resolution limit.
    ax.axvspan(fx, 1.0 / n_neg, color=t["context"], alpha=0.35, lw=0, zorder=0)
    ax.axhspan(fy, 1.0 / n_pos, color=t["context"], alpha=0.35, lw=0, zorder=0)
    grid = np.geomspace(1.0 / n_neg, 1.0, 60)
    for i, (r, pos, neg, _) in enumerate(reversed(rows)):
        fa, miss = _det_curve(pos, neg)
        fa, miss = np.maximum(fa, fx), np.maximum(miss, fy)
        if any(r is q[0] for q in top):
            col, ls = S.emphasis(r["approach"])
        if r is top[0][0]:  # one band only: four overlapping bands turn to mud
            lo, hi = _miss_boot(*sgy[id(r)], grid)
            ax.fill_between(grid, np.maximum(lo, fy), np.maximum(hi, fy), color=col,
                            alpha=t["band_alpha"], lw=0, zorder=3, step="post")
        if any(r is q[0] for q in top):
            ax.step(fa, miss, where="post", color=col, lw=S.LW, ls=ls, zorder=6 + i)
        else:
            ax.step(fa, miss, where="post", color=t["context"], lw=S.LW_CONTEXT, zorder=2)
    chance = np.geomspace(fx, 1.0, 200)
    ax.plot(chance, np.maximum(1 - chance, fy), color=t["ink2"], lw=0.9,
            ls=(0, (3, 3)), zorder=1)
    ax.text(0.5, 0.42, "chance", color=t["ink2"], fontsize=S.FONT_NOTE, ha="right",
            va="top")
    for f in DET_FA:
        ax.axvline(f, color=t["axis"], lw=0.9, ls=(0, (1, 2)), zorder=1)
        ax.text(f, fy * 1.15, f" {f:.0%} false alarms", rotation=90, va="bottom",
                ha="right", fontsize=S.FONT_NOTE, color=t["ink2"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(fx, 1.0)
    ax.set_ylim(fy, 1.0)
    S.log_axis(ax, "x")
    S.log_axis(ax, "y")
    ax.set_xlabel("false-alarm rate (log): share of drone-free clips flagged")
    ax.set_ylabel("miss rate (log): share of drone clips missed")
    S.style_axis(ax)

    # Ranked key: miss rate at the marked operating points with its interval, and
    # the ROC-AUC with the producer's recording-grouped CI (this merges the old ROC
    # figure: on this split every ROC curve hugs the corner, the DET spreads them).
    x0, y = 1.04, 0.98
    ax.text(x0, y, f"top {len(top)} by misses at 1% false alarms",
            transform=ax.transAxes, fontsize=S.FONT_BASE - 0.5, color=t["ink2"], va="top")
    y -= 0.08
    for r, pos, neg, m in top:
        col, ls = S.emphasis(r["approach"])
        lo, hi = boots[id(r)]
        ax.plot([x0, x0 + 0.07], [y - 0.012, y - 0.012], color=col, lw=S.LW + 0.5, ls=ls,
                transform=ax.transAxes, clip_on=False, solid_capstyle="round")
        ax.text(x0 + 0.08, y, S.display(r["approach"]), transform=ax.transAxes,
                fontsize=S.FONT_BASE, fontweight="bold", color=t["ink"], va="top")
        lines = [f"misses {m[j]:.1%} [{lo[j]:.1%}-{hi[j]:.1%}] at {f:.0%} FA"
                 for j, f in enumerate(DET_FA)]
        lines.append(f"ROC-AUC {_auc(r):.3f}{_ci_text(S.ci_or_bootstrap(r))}")
        for j, line in enumerate(lines):
            ax.text(x0 + 0.08, y - 0.045 * (j + 1), line, transform=ax.transAxes,
                    fontsize=S.FONT_BASE - 1, color=t["ink2"], va="top")
        y -= 0.045 * len(lines) + 0.075
    if len(rows) > TOP_N:
        rest = [_auc(q[0]) for q in rows[TOP_N:]]
        ax.plot([x0, x0 + 0.06], [y - 0.012, y - 0.012], color=t["context"], lw=2,
                transform=ax.transAxes, clip_on=False)
        ax.text(x0 + 0.08, y, f"{len(rows) - TOP_N} others", transform=ax.transAxes,
                fontsize=S.FONT_BASE, color=t["ink2"], va="top")
        ax.text(x0 + 0.08, y - 0.045, f"ROC-AUC {min(rest):.3f}-{max(rest):.3f}",
                transform=ax.transAxes, fontsize=S.FONT_BASE - 1, color=t["ink2"], va="top")

    # Takeaway from the data: the spread of the top four at 1% false alarms and
    # whether their intervals overlap (then this split cannot rank them).
    m1 = [q[3][0] for q in top]
    los = [boots[id(q[0])][0][0] for q in top]
    his = [boots[id(q[0])][1][0] for q in top]
    overlap = max(los) <= min(his)
    title = (f"In-distribution, the top {len(top)} miss {min(m1):.1%}-{max(m1):.1%} of drones "
             "at 1% false alarms")
    sub = ("Their intervals overlap, so this split cannot rank them; the held-out test in "
           "honest_gap can. " if overlap else "")
    sub += ("Both axes log, lower left is better. DADS test split, no recording shared "
            "with the fit split, but one collection, so optimistic.")
    S.header(fig, title, sub)
    ci_auc = S.ci_desc(top[0][0])
    if grouped:
        unit = (f"95% bootstrap over the {n_grp} recording groups of the test split, "
                f"resampled within each class ({DET_BOOT} resamples)")
    else:
        unit = (f"95% bootstrap over clips stratified by class ({DET_BOOT} resamples). "
                "The per-clip scores carry no recording id, so these intervals ignore "
                "within-recording correlation and are too narrow")
    S.footnote(fig, f"Band (best detector only) and miss intervals: {unit}"
               + (f"; ROC-AUC uses the run's {ci_auc}." if ci_auc else ".")
               + f" Shaded strips: below one clip (n_pos = {n_pos}, n_neg = {n_neg}), "
               "zero rates are drawn on the axis floor.")
    _stamp(fig, stamp)
    S.save(fig, out, "det", th)
    return True


# ---------------------------------------------------------------------------
# Calibration: are the scores probabilities? Every approach emits a confidence
# in [0, 1] and the README reports recall at the fixed 0.5 threshold, so the
# reader needs to know whether 0.5 means anything, here and on held-out data.

CAL_BINS = 10
CAL_MIN_N = 10  # a bin with fewer clips gets no reliability dot


def _reliability(r):
    import numpy as np

    pos, neg = _split_scores(r)
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    b = np.clip((s * CAL_BINS).astype(int), 0, CAL_BINS - 1)
    n = np.bincount(b, minlength=CAL_BINS)
    conf = np.array([s[b == k].mean() if n[k] else np.nan for k in range(CAL_BINS)])
    frac = np.array([y[b == k].mean() if n[k] else np.nan for k in range(CAL_BINS)])
    ece = float(np.nansum(np.abs(frac - conf) * n) / len(s))
    return conf, frac, n, ece


def plot_calibration(results, results_dir, out, th, stamp):
    rel = {S.canonical(r["approach"]): (r, _reliability(r)) for r in results
           if len(_split_scores(r)[0]) >= 10}
    if not rel:
        print("calibration: no per-clip scores in the result JSON - skipped")
        return False
    das = S.load_json(results_dir / "heldoutdas.json")
    held = {}
    if isinstance(das, dict):
        held = {S.canonical(a["approach"]): S.num(a.get("brier"))
                for a in das.get("approaches", [])}
    t = S.apply(th)
    panels = [k for k in S.APPROACH_SLOT if k in rel][:8]

    fig = plt.figure(figsize=(11.0, 6.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.30, left=0.045,
                          right=0.93, top=0.78, bottom=0.17)
    ncol = 4
    nrow = -(-len(panels) // ncol)
    gl = gs[0, 0].subgridspec(nrow, ncol, wspace=0.16, hspace=0.42)
    axes = []
    for i, k in enumerate(panels):
        ax = fig.add_subplot(gl[i // ncol, i % ncol],
                             sharex=axes[0] if axes else None,
                             sharey=axes[0] if axes else None)
        axes.append(ax)
        r, (conf, frac, n, ece) = rel[k]
        col = S.color(k)
        share = n / n.sum()
        centers = (np.arange(CAL_BINS) + 0.5) / CAL_BINS
        ax.bar(centers, share * 0.5, width=1.0 / CAL_BINS * 0.85, color=t["context"],
               lw=0, zorder=1)
        ax.plot([0, 1], [0, 1], color=t["ink2"], lw=0.8, ls=(0, (3, 3)), zorder=2)
        ok = n >= CAL_MIN_N
        # Dots only: joining two corner bins would draw calibration where no clip lies.
        ax.plot(conf[ok], frac[ok], "o", color=col, ms=5.5, mec=t["surface"], mew=0.8,
                zorder=4, clip_on=False)
        ax.set_title(S.display(k), fontsize=S.FONT_BASE - 2, pad=3)
        ax.text(0.04, 0.95, f"ECE {ece:.3f}", transform=ax.transAxes, va="top",
                fontsize=S.FONT_BASE - 1.5, color=t["ink"])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.tick_params(labelsize=S.FONT_BASE - 1.5)
        S.style_axis(ax)
        if i % ncol:
            plt.setp(ax.get_yticklabels(), visible=False)
        if i // ncol < nrow - 1 and i + ncol < len(panels):
            plt.setp(ax.get_xticklabels(), visible=False)
    # Axis labels for the whole block, placed in figure space under/left of it.
    bb = gs[0, 0].get_position(fig)
    fig.text((bb.x0 + bb.x1) / 2, bb.y0 - 0.06, "score (binned)", ha="center",
             fontsize=S.FONT_BASE - 0.5, color=t["ink2"])
    fig.text(bb.x0 - 0.035, (bb.y0 + bb.y1) / 2, "observed drone share", rotation=90,
             va="center", fontsize=S.FONT_BASE - 0.5, color=t["ink2"])
    fig.text(bb.x0, bb.y1 + 0.035, "Reliability on the DADS test split",
             fontsize=S.FONT_BASE + 1, fontweight="bold", color=t["ink"])

    # Right: Brier score, in-distribution vs DroneAudioSet, every approach.
    axb = fig.add_subplot(gs[0, 1])
    names = [k for k in rel if S.finite(held.get(k, float("nan")))] or list(rel)
    names.sort(key=lambda k: held.get(k, S.num(rel[k][0].get("brier"))), reverse=True)
    ys = range(len(names))
    for y, k in zip(ys, names):
        col = S.color(k)
        bi = S.num(rel[k][0].get("brier"))
        bh = held.get(k, float("nan"))
        if S.finite(bi) and S.finite(bh):
            axb.plot([bi, bh], [y, y], color=t["context"], lw=4, solid_capstyle="round",
                     zorder=1)
        if S.finite(bi):
            axb.plot(bi, y, "o", ms=S.MS, mfc="none", mec=col, mew=1.6, zorder=4)
        if S.finite(bh):
            axb.plot(bh, y, "o", ms=S.MS + 1, color=col, mec=t["surface"], mew=1.0, zorder=5)
            left = S.finite(bi) and bh < bi  # label on the side away from the bar
            axb.annotate(f"{bh:.2f}", (bh, y), xytext=(-8 if left else 8, 0),
                         textcoords="offset points", ha="right" if left else "left",
                         va="center", fontsize=S.FONT_BASE - 1, color=t["ink"])
    axb.axvline(0.25, color=t["ink2"], lw=0.9, ls=(0, (3, 3)), zorder=0)
    axb.text(0.25, len(names) - 0.4, " constant 0.5", color=t["ink2"],
             fontsize=S.FONT_NOTE, va="bottom", ha="left")
    axb.set_yticks(list(ys))
    axb.set_yticklabels([S.display(k) for k in names], fontsize=S.FONT_BASE - 1)
    for lab, k in zip(axb.get_yticklabels(), names):
        lab.set_color(t["ink"])
        lab.set_fontweight("bold" if S.is_highlight(k) else "normal")
    axb.set_ylim(-0.6, len(names) - 0.1)
    axb.set_xlim(0, max(0.4, max((v for v in held.values() if S.finite(v)), default=0) + 0.06))
    axb.set_xlabel("Brier score (lower is better)")
    S.style_axis(axb, "x")
    axb.spines["left"].set_visible(False)
    axb.set_title("Brier score: in-distribution vs held-out", pad=22)
    key = [Line2D([], [], ls="none", marker="o", ms=S.MS, mfc="none", mec=t["ink2"],
                  mew=1.6, label="in-distribution (DADS)")]
    if held:
        key.append(Line2D([], [], ls="none", marker="o", ms=S.MS + 1, color=t["ink2"],
                          label="DroneAudioSet"))
    axb.legend(handles=key, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2,
               borderaxespad=0.1, handletextpad=0.3, columnspacing=1.0,
               fontsize=S.FONT_BASE - 1)

    eces = [rel[k][1][3] for k in panels]
    worse = [k for k in names if held.get(k, 0) > 0.25]
    if held:
        title = (f"Most scores look calibrated in-distribution; on DroneAudioSet {len(worse)} of "
                 f"{len(names)} are worse than a constant 0.5")
    else:
        title = "How far can the scores be read as probabilities?"
    sub = (f"Left: reliability of the coloured approaches on the DADS test split "
           f"(ECE {min(eces):.3f}-{max(eces):.3f}); nearly every clip scores near 0 or 1. ")
    if held:
        sub += ("Right: Brier score rises on held-out data, so a fixed 0.5 alarm threshold "
                "does not transfer; re-set it on local background sound.")
    S.header(fig, title, sub)
    r0 = rel[panels[0]][0]
    S.footnote(fig, f"Reliability: {CAL_BINS} equal-width score bins, dots only for bins "
               f"with at least {CAL_MIN_N} clips, grey bars = share of test clips per bin "
               f"(half height; n = {r0.get('n_pos', '?')} drone + {r0.get('n_neg', '?')} "
               "drone-free clips). ECE = clip-weighted mean gap to the diagonal. The result "
               "files carry no Brier CI, so the right panel shows point estimates. "
               "Dashed line at 0.25: Brier of a detector that always outputs 0.5.")
    _stamp(fig, stamp)
    S.save(fig, out, "calibration", th)
    return True


def main() -> int:
    a = S.cli("Render every benchmark figure.")
    import honest
    import pareto
    import ratesweep
    import robustness

    results = load_results(a.results)
    rendered = 0
    for th in S.themes(a.theme):
        if results:
            print(f"loaded {len(results)} approach result(s): "
                  f"{', '.join(r['approach'] for r in results)}")
            rendered += bool(plot_det(results, a.out, th, a.stamp))
            rendered += bool(plot_calibration(results, a.results, a.out, th, a.stamp))
        else:
            print(f"no per-approach result JSON in {a.results} - core plots skipped",
                  file=sys.stderr)
        for mod in (honest, pareto, robustness, ratesweep):
            rendered += bool(mod.render(a.results, a.out, th, a.stamp))
    if not rendered:
        print("nothing rendered - run drone-bench and the analysis bins first",
              file=sys.stderr)
        return 1
    print(f"rendered {rendered} figure set(s) into {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
