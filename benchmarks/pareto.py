#!/usr/bin/env python3
"""Speed vs accuracy Pareto view from ``pareto.json`` (+ ``heldoutdas.json``).

The Rust ``pareto`` binary emits one row per approach with its measured
latency, ROC-AUC, hardware tier and a ``pareto_frontier`` flag.

  * x - latency in microseconds per 1024-sample frame, log scale (left = faster)
  * y - ROC-AUC (up = better)
  * colour = the approach (same colour as every other figure), marker = tier
  * the frontier (no other approach is both faster AND more accurate) is the
    stepped ink line; every point is direct-labelled

When ``heldoutdas.json`` is present a second panel re-plots the same latencies
against ROC-AUC on the held-out DroneAudioSet, with the frontier recomputed:
the honest answer to "what does speed buy you". DroneAudioSet is near-field
and indoors, so it does not replace a test on many different drone models.

The in-distribution ROC-AUC (and its CI) is taken from the per-approach
``<approach>.json`` files when they exist, so the left panel shows the same
recording-grouped split as the README table; ``pareto.json`` then only supplies
latency and tier, and the frontier is recomputed from the plotted values.

Output: ``pareto.png`` / ``.svg``.
"""
from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style as S


def _lat(r):
    return max(S.num(r.get("latency_us_per_frame"), 0.0), 1e-3)


def frontier(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Non-dominated set for (cost asc, quality desc), sorted by cost."""
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    out, best = [], float("-inf")
    for p in pts:
        if p[1] > best:
            out.append(p)
            best = p[1]
    return out


def _panel(ax, rows, qkey, title, xlim, ci_key=None, flagged=None, chance=False):
    t = S.theme()
    items, pts, segs = [], [], []
    for r in sorted(rows, key=lambda r: S.is_highlight(r["approach"])):
        q = S.num(r.get(qkey))
        if not S.finite(q):
            continue
        x = _lat(r)
        col = S.color(r["approach"])
        ci = r.get(ci_key) if ci_key else S.get_ci(r, qkey)
        if ci:
            ax.plot([x, x], ci, color=col, lw=1.4, zorder=3, solid_capstyle="butt")
            segs.append(((x, ci[0]), (x, ci[1])))
        ax.plot(x, q, S.TIER_MARKER.get(r.get("tier"), "o"), ms=S.MS + 1.5, color=col,
                mec=t["surface"], mew=1.2, zorder=S.zorder(r["approach"]) + 2)
        items.append((S.display(r["approach"]), x, q, col))
        pts.append((x, q, r["approach"]))
    if flagged is not None:
        fr = sorted(((x, q, a) for x, q, a in pts if a in flagged), key=lambda p: p[0])
    else:
        fr = frontier(pts)
    if len(fr) >= 1:
        xs, ys = [], []
        for i, (x, q, _) in enumerate(fr):
            if i:
                xs.append(x)
                ys.append(ys[-1])
            xs.append(x)
            ys.append(q)
        ax.plot(xs, ys, color=t["ink"], lw=1.2, ls=(0, (4, 2)), zorder=2)
        segs += [((xs[k], ys[k]), (xs[k + 1], ys[k + 1])) for k in range(len(xs) - 1)]
        for x, q, _ in fr:
            ax.plot(x, q, "o", ms=S.MS + 6, mfc="none", mec=t["ink"], mew=0.9, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ylo, yhi = ax.get_ylim()
    pad = (yhi - ylo) * 0.08
    ax.set_ylim(ylo - pad, yhi + 2.2 * pad)  # headroom: labels for the ~1.0 cluster
    ax.set_yticks([v for v in ax.get_yticks() if ylo - pad <= v <= 1.0])
    S.log_axis(ax, "x")
    S.style_axis(ax)
    ax.set_title(title)
    if chance and min((p[1] for p in pts), default=1.0) < 0.6:
        S.chance_line(ax, 0.5)
    S.point_labels(ax, items, segments=segs, ring_pt=S.MS + 6)
    return len(items)


def render(results: pathlib.Path, out: pathlib.Path, theme_name: str, stamp=None) -> bool:
    data = S.load_json(results / "pareto.json")
    rows = data if isinstance(data, list) else (data or {}).get("rows", [])
    rows = [r for r in rows if isinstance(r, dict) and "approach" in r]
    if not rows:
        print("pareto: no pareto.json - skipped (run the `pareto` binary)")
        return False
    t = S.apply(theme_name)
    held = S.load_json(results / "heldoutdas.json")
    unseen = {}
    if isinstance(held, dict):
        for a in held.get("approaches", []):
            unseen[S.canonical(a["approach"])] = a
    fixture = S.is_fixture(held) or S.is_fixture(data if isinstance(data, dict) else None)

    both = bool(unseen)
    fig = plt.figure(figsize=(11.0 if both else 8.0, 5.6))
    if both:
        gs = fig.add_gridspec(1, 2, wspace=0.16, left=0.065, right=0.975, top=0.72,
                              bottom=0.16)
        ax = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
    else:
        ax = fig.add_axes([0.09, 0.12, 0.86, 0.62])
        ax2 = None

    # Same split as the README: prefer the per-approach drone-bench results.
    main = {}
    for p in sorted(results.glob("*.json")):
        d = S.load_json(p)
        if isinstance(d, dict) and "approach" in d and "roc_auc" in d and "run_meta" in d:
            main[S.canonical(d["approach"])] = d
    if main:
        rows = [dict(r, roc_auc=S.num(main[S.canonical(r["approach"])].get("roc_auc")),
                     _ci_ind=S.ci_or_bootstrap(main[S.canonical(r["approach"])]))
                if S.canonical(r["approach"]) in main else r for r in rows]
    flagged = None if main else ({r["approach"] for r in rows if r.get("pareto_frontier")}
                                 or None)
    lats = [_lat(r) for r in rows]
    xlim = (min(lats) / 1.8, max(lats) * 4.5)  # same x range in both panels
    _panel(ax, rows, "roc_auc", "In-distribution ROC-AUC (same collection, optimistic)",
           xlim, ci_key="_ci_ind" if main else None, flagged=flagged)
    ax.set_ylabel("ROC-AUC")
    ax.set_xlabel("latency: microseconds per 1024-sample frame (log scale)")
    rows2 = []
    if ax2 is not None:
        for r in rows:
            u = unseen.get(S.canonical(r["approach"]))
            if u is None:
                continue
            rows2.append(dict(r, roc_auc_unseen=S.num(u.get("roc_auc")),
                              _ci=S.get_ci(u, "roc_auc", "ci")))
        n2 = _panel(ax2, rows2, "roc_auc_unseen",
                    "ROC-AUC on held-out DroneAudioSet (honest)", xlim, ci_key="_ci",
                    chance=True)
        ax2.set_xlabel("latency: microseconds per 1024-sample frame (log scale)")
        if n2 < len(rows):
            ax2.text(1.0, -0.13, f"{len(rows) - n2} approaches without a heldoutdas run "
                     "are not shown", transform=ax2.transAxes, ha="right", va="top",
                     fontsize=S.FONT_NOTE, color=t["ink2"])

    ink2 = t["ink2"]
    key = [Line2D([], [], ls="none", marker=m, ms=S.MS, color=ink2, label=S.TIER_LABEL[k])
           for k, m in S.TIER_MARKER.items()]
    key.append(Line2D([], [], color=t["ink"], lw=1.2, ls=(0, (4, 2)), marker="o",
                      ms=S.MS + 4, mfc="none", mec=t["ink"], mew=0.9,
                      label="Pareto frontier"))
    fig.legend(handles=key, loc="upper left", bbox_to_anchor=(0.012, 0.865),
               ncol=4, handletextpad=0.4, columnspacing=1.6, fontsize=S.FONT_BASE - 0.5)
    title = "Speed vs accuracy: what each hardware tier buys"
    sub = ("Upper left is better. Colour = approach, marker = hardware tier. The frontier "
           "joins approaches that nothing beats on both axes.")
    if ax2 is not None and rows2:
        best = max(rows2, key=lambda r: r["roc_auc_unseen"])
        lat0 = min(_lat(r) for r in rows2)
        fast = max((r for r in rows2 if _lat(r) <= 2 * lat0), key=lambda r: r["roc_auc_unseen"])
        ratio = _lat(best) / _lat(fast)
        if fast is not best and ratio >= 3:
            title = (f"Held out, {S.display(fast['approach'])} reaches "
                     f"{fast['roc_auc_unseen']:.3f} at {_lat(fast):.0f} us per frame; "
                     f"{S.display(best['approach'])} needs {ratio:.0f}x more for "
                     f"{best['roc_auc_unseen']:.3f}")
    S.header(fig, title, sub)
    das_ci = None
    if isinstance(held, dict) and held.get("approaches"):
        das_ci = S.ci_desc(held["approaches"][0])
    ind_ci = S.ci_desc(next(iter(main.values()))) if main else None
    notes = []
    if ind_ci:
        notes.append(f"in-distribution {ind_ci}")
    if das_ci:
        notes.append(f"DroneAudioSet {das_ci}")
    S.footnote(fig, ("Vertical lines: " + "; ".join(notes) + ". " if notes else "")
               + "Latency: inference time per 1024-sample frame, one stream, measured by the "
               "`pareto` bin on the benchmark machine, not on the target hardware.")
    if stamp or fixture:
        S.stamp(fig, stamp or "FIXTURE DATA - NOT A RESULT")
    S.save(fig, out, "pareto", theme_name)
    return True


def main() -> int:
    a = S.cli(__doc__.splitlines()[0])
    ok = [render(a.results, a.out, th, a.stamp) for th in S.themes(a.theme)]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
