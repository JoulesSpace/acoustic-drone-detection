#!/usr/bin/env python3
"""The honest picture: in-distribution vs cross-dataset vs held-out DroneAudioSet.

One row per approach (including the upstream mel-CNN). Left panel, a dumbbell
on ROC-AUC with three marks per row:

  * hollow ring    - in-distribution DADS split (grouped by recording, optimistic)
  * filled dot     - ``heldoutdas``: DroneAudioSet, held out on both classes

and two optional local marks: a small square for a local cross-dataset
``xeval`` run (only when ``xeval.json`` exists) and a diamond for the
``heldout-local`` run on local recordings of unseen drone models (only when
``heldout_local.json`` exists).

The grey bar is the drop from the inflated number to the most honest number
available for that row. Right panel: recall on DroneAudioSet at the fixed 0.5
threshold and at the DADS-calibrated threshold, always next to the false-alarm
rate on the DroneAudioSet negatives at 0.5. DroneAudioSet is near-field and
indoors with few airframes, so it does not replace a test on many different
drone models.

Training seed moves the DroneAudioSet numbers more than the per-recording
bootstrap CI shows. With several seed files (``seeds/heldoutdas_s<N>.json``,
``seeds/cnn_s<N>.json``) every DroneAudioSet mark is the median over seeds, its
line is the range (min-max) over seeds, and rows are sorted by the median; the
footnote says so. With one run it falls back to that run and its bootstrap CI.

Inputs (all optional, missing ones degrade gracefully):
``xeval.json``, ``seeds/heldoutdas_s<N>.json`` (else ``heldoutdas.json``),
``heldout_local.json``, ``seeds/cnn_s<N>.json`` (else ``cnn.json``) and the
per-approach ``<approach>.json`` files (fallback for the in-distribution AUC).
Output: ``honest_gap.png`` / ``.svg``.
"""
from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style as S

RING_MS = S.MS + 5  # in-distribution ring, larger than the held-out dot


def _seed_fill(r: dict, runs: list[dict]) -> None:
    """DroneAudioSet fields from one approach's per-seed results: the median
    over seeds as the mark and the range (min-max) over seeds as its line."""
    r["unseen"], r["unseen_ci"] = S.seed_spread(a.get("roc_auc") for a in runs)
    r["rec_fixed"], r["rec_fixed_ci"] = S.seed_spread(a.get("recall_fixed") for a in runs)
    r["rec_cal"], r["rec_cal_ci"] = S.seed_spread(a.get("recall_calibrated") for a in runs)
    r["fa_fixed"] = S.seed_spread(a.get("fpr_fixed") for a in runs)[0]


def collect(results: pathlib.Path) -> tuple[dict[str, dict], bool, dict]:
    """Rows per approach, the fixture flag, and run metadata for the captions
    (sample sizes and how each confidence interval was resampled)."""
    rows: dict[str, dict] = {}
    meta: dict = {}

    def row(name):
        return rows.setdefault(S.canonical(name), {"name": S.canonical(name)})

    docs: list = []
    # Per-approach in-distribution results (fallback source).
    for p in sorted(results.glob("*.json")):
        d = S.load_json(p)
        if isinstance(d, dict) and "approach" in d and "roc_auc" in d:
            r = row(d["approach"])
            r.setdefault("indist", S.num(d.get("roc_auc")))
            r.setdefault("indist_ci", S.ci_or_bootstrap(d))
            meta.setdefault("ind_ci", S.ci_desc(d))
            meta.setdefault("ind_n", (d.get("n_pos"), d.get("n_neg")))

    xe = S.load_json(results / "xeval.json")
    docs.append(xe)
    if isinstance(xe, dict):
        for a in xe.get("experiment_a_cross_dataset", []):
            r = row(a["approach"])
            r["xeval"] = S.num(a.get("cross_roc_auc"))
            r["xeval_ci"] = S.get_ci(a, "cross_roc_auc")
            if S.finite(S.num(a.get("indist_roc_auc"))):
                r["indist"] = S.num(a.get("indist_roc_auc"))  # same fitted model
                r["indist_ci"] = S.get_ci(a, "indist_roc_auc")

    das_runs = S.seed_runs(results, "heldoutdas")
    docs += [d for _, d in das_runs]
    multi = len(das_runs) > 1
    meta["seeds"] = [s for s, _ in das_runs]
    if das_runs:
        das = das_runs[0][1]
        meta["das_n"] = (das.get("n_test_pos"), das.get("n_test_neg"),
                         das.get("n_test_recordings"))
        per: dict[str, list[dict]] = {}
        for _, d in das_runs:
            for a in d.get("approaches", []):
                per.setdefault(a["approach"], []).append(a)
        for name, runs in per.items():
            meta.setdefault("das_ci", S.ci_desc(runs[0]))
            r = row(name)
            if multi:
                _seed_fill(r, runs)
            else:
                a = runs[0]
                r["unseen"] = S.num(a.get("roc_auc"))
                r["unseen_ci"] = S.get_ci(a, "roc_auc", "ci")
                r["rec_fixed"] = S.num(a.get("recall_fixed"))
                r["rec_fixed_ci"] = S.get_ci(a, "recall_fixed", "ci", "recall")
                r["rec_cal"] = S.num(a.get("recall_calibrated"))
                r["rec_cal_ci"] = S.get_ci(a, "recall_calibrated", "ci_calibrated",
                                           "recall")
                r["fa_fixed"] = S.num(a.get("fpr_fixed"))

    # Optional local run on unseen drone models (never shipped with the repo).
    loc = S.load_json(results / "heldout_local.json")
    docs.append(loc)
    if isinstance(loc, dict):
        for a in loc.get("approaches", []):
            r = row(a["approach"])
            r["local"] = S.num(a.get("roc_auc"))
            r["local_ci"] = S.get_ci(a, "roc_auc", "ci")

    cnn_runs = S.seed_runs(results, "cnn")
    docs += [d for _, d in cnn_runs]
    if cnn_runs:
        r = row("mel_cnn")
        cnn = cnn_runs[0][1]
        if len(cnn_runs) > 1:
            # In-distribution: median over seeds, no interval (the ring stays a
            # point, like every other in-distribution mark without a CI).
            r["indist"] = S.seed_spread((d.get("in_distribution") or {}).get("roc_auc")
                                        for _, d in cnn_runs)[0]
            held = [d["heldoutdas"] for _, d in cnn_runs if d.get("heldoutdas")]
            if held:
                _seed_fill(r, held)
        else:
            ind = cnn.get("in_distribution") or {}
            d = cnn.get("heldoutdas") or {}
            r["indist"] = S.num(ind.get("roc_auc"))
            r["indist_ci"] = S.get_ci(ind, "roc_auc")
            if d:
                r["unseen"] = S.num(d.get("roc_auc"))
                r["unseen_ci"] = S.get_ci(d, "roc_auc")
                r["rec_fixed"] = S.num(d.get("recall_fixed"))
                r["rec_cal"] = S.num(d.get("recall_calibrated"))
                r["fa_fixed"] = S.num(d.get("fpr_fixed"))
        lo = cnn.get("heldout_local") or {}
        if lo:
            r["local"] = S.num(lo.get("roc_auc"))

    # Keep only rows with at least one honest number: the figure is about the gap.
    rows = {k: v for k, v in rows.items()
            if S.finite(v.get("xeval", float("nan"))) or S.finite(v.get("unseen", float("nan")))}
    return rows, S.is_fixture(*docs), meta


def _sort_key(r):
    u = r.get("unseen", float("nan"))
    x = r.get("xeval", float("nan"))
    return (0 if S.finite(u) else 1, -(u if S.finite(u) else x))


def _err(ax, ci, y, col, lw=1.4):
    if ci:
        ax.plot(ci, [y, y], color=col, lw=lw, solid_capstyle="butt", zorder=3, alpha=0.9)


def render(results: pathlib.Path, out: pathlib.Path, theme_name: str, stamp=None) -> bool:
    rows, fixture, meta = collect(results)
    if not rows:
        print("honest: no xeval.json / heldoutdas.json / cnn.json - skipped")
        return False
    t = S.apply(theme_name)
    order = sorted(rows.values(), key=_sort_key)
    n = len(order)
    has_recall = any(S.finite(r.get("rec_fixed", float("nan"))) for r in order)
    has_local = any(S.finite(r.get("local", float("nan"))) for r in order)
    has_xeval = any(S.finite(r.get("xeval", float("nan"))) for r in order)

    h = max(4.2, 1.55 + 0.34 * n)
    fig = plt.figure(figsize=(11.0, h))
    top = 1 - 104 / (h * 72)
    bottom = 80 / (h * 72)  # room for the axis label and a three-line footnote
    if has_recall:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.06,
                              left=0.17, right=0.855, top=top, bottom=bottom)
        ax = fig.add_subplot(gs[0, 0])
        axr = fig.add_subplot(gs[0, 1], sharey=ax)
    else:
        ax = fig.add_axes([0.17, bottom, 0.8, top - bottom])
        axr = None

    ys = list(range(n))[::-1]
    for y, r in zip(ys, order):
        col = S.color(r["name"])
        ind, xe, un = (r.get(k, float("nan")) for k in ("indist", "xeval", "unseen"))
        honest = un if S.finite(un) else xe
        if S.finite(ind) and S.finite(honest):
            ax.plot([honest, ind], [y, y], color=t["context"], lw=5.0,
                    solid_capstyle="round", zorder=1)
        if S.finite(ind):
            # Large hollow ring drawn on top: when the in-distribution and the
            # held-out scores coincide (hps), the dot sits inside the ring
            # instead of hiding it.
            _err(ax, r.get("indist_ci"), y, col, 1.0)
            ax.plot(ind, y, "o", ms=RING_MS, mfc="none", mec=col, mew=1.6, zorder=7)
        if S.finite(xe):
            _err(ax, r.get("xeval_ci"), y, col, 1.0)
            ax.plot(xe, y, "s", ms=S.MS - 1.5, color=col, mec=t["surface"], mew=1.0,
                    alpha=0.75 if S.finite(un) else 1.0, zorder=5)
        if S.finite(un):
            _err(ax, r.get("unseen_ci"), y, col, 2.0)
            ax.plot(un, y, "o", ms=S.MS + 2, color=col, mec=t["surface"], mew=1.4, zorder=6)
        lc = r.get("local", float("nan"))
        if S.finite(lc):
            _err(ax, r.get("local_ci"), y, col, 1.0)
            ax.plot(lc, y, "D", ms=S.MS - 1, mfc=t["surface"], mec=col, mew=1.4, zorder=5)
        if S.finite(honest):
            lows = [v for v in (ind, xe, un) if S.finite(v)]
            lows += [c[0] for c in (r.get("indist_ci"), r.get("xeval_ci"), r.get("unseen_ci")) if c]
            ax.annotate(f"{honest:.2f}", (min(lows), y), xytext=(-9, 0),
                        textcoords="offset points", ha="right", va="center",
                        fontsize=S.FONT_BASE - 0.5, color=t["ink"],
                        fontweight="bold" if S.finite(un) else "normal")

    n_un = sum(1 for r in order if S.finite(r.get("unseen", float("nan"))))
    if 0 < n_un < n:
        ysep = n - n_un - 0.5
        for a_ in (ax, axr):
            if a_ is not None:
                a_.axhline(ysep, color=t["axis"], lw=0.8, zorder=0)
        ax.text(0.005, ysep - 0.12, "no DroneAudioSet run: cross-dataset only",
                color=t["ink2"], fontsize=S.FONT_NOTE, va="top", ha="left",
                transform=ax.get_yaxis_transform())
    S.chance_line(ax, 0.5, horizontal=False)
    ax.text(0.505, -0.62, "chance", color=t["ink2"], fontsize=S.FONT_NOTE,
            ha="left", va="bottom")
    ax.set_xlim(0.0, 1.04)
    ax.set_ylim(-0.7, n - 0.2)
    ax.set_yticks(ys)
    ax.set_yticklabels([S.display(r["name"]) for r in order])
    for lab, r in zip(ax.get_yticklabels(), order):
        lab.set_color(t["ink"])
        if S.is_highlight(r["name"]):
            lab.set_fontweight("bold")
    ax.set_xlabel("ROC-AUC")
    S.style_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_title("ROC-AUC: what you see in-distribution vs what survives", pad=20)

    # Mark key (in-figure, above the plot, instead of a legend box).
    ink2 = t["ink2"]
    key = [
        Line2D([], [], ls="none", marker="o", ms=RING_MS, mfc="none", mec=ink2,
               mew=1.6, label="in-dist (DADS)" if has_local else "in-distribution (DADS)"),
    ]
    if has_xeval:
        key.append(Line2D([], [], ls="none", marker="s", ms=S.MS - 1.5, color=ink2,
                          label="local cross-dataset"))
    key.append(Line2D([], [], ls="none", marker="o", ms=S.MS + 2, color=ink2,
                      label=("DroneAudioSet" if has_local else "DroneAudioSet (held out)")
                      + (", seed median" if len(meta.get("seeds", [])) > 1 else "")))
    if has_local:
        key.append(Line2D([], [], ls="none", marker="D", ms=S.MS - 1, mfc=t["surface"],
                          mec=ink2, mew=1.4, label="local models"))
    ax.legend(handles=key, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(key),
              borderaxespad=0.2, handletextpad=0.3,
              columnspacing=0.8 if has_local else 1.2,
              fontsize=S.FONT_BASE - 0.5)

    if axr is not None:
        for y, r in zip(ys, order):
            col = S.color(r["name"])
            rf, rc = r.get("rec_fixed", float("nan")), r.get("rec_cal", float("nan"))
            if S.finite(rf) and S.finite(rc):
                axr.plot([rf, rc], [y, y], color=t["context"], lw=2.0, zorder=1)
            if S.finite(rc):
                _err(axr, r.get("rec_cal_ci"), y, col, 1.0)
                axr.plot(rc, y, "o", ms=S.MS, mfc=t["surface"], mec=col, mew=1.8, zorder=4)
            if S.finite(rf):
                _err(axr, r.get("rec_fixed_ci"), y, col, 2.0)
                axr.plot(rf, y, "o", ms=S.MS + 1, color=col, mec=t["surface"], mew=1.2,
                         zorder=5)
            best = max((v for v in (rf, rc) if S.finite(v)), default=float("nan"))
            his = [v for v in (rf, rc) if S.finite(v)]
            his += [c[1] for c in (r.get("rec_fixed_ci"), r.get("rec_cal_ci")) if c]
            if S.finite(best):
                axr.annotate(f"{best:.2f}", (max(his), y), xytext=(9, 0),
                             textcoords="offset points", ha="left", va="center",
                             fontsize=S.FONT_BASE - 0.5, color=t["ink"])
            # False-alarm column: recall means little if the approach fires on
            # every negative clip too (rf close to fa = no better than chance).
            fa = r.get("fa_fixed", float("nan"))
            if S.finite(fa):
                trivial = S.finite(rf) and rf > 0.2 and rf - fa < 0.10
                axr.text(1.17, y, f"{fa:.0%}" + ("  flags all" if trivial else ""),
                         transform=axr.get_yaxis_transform(), ha="left", va="center",
                         fontsize=S.FONT_BASE - 0.5, clip_on=False,
                         color=t["ink"] if trivial else t["ink2"],
                         fontweight="bold" if trivial else "normal")
        axr.set_xlim(0.0, 1.08)
        if any(S.finite(r.get("fa_fixed", float("nan"))) for r in order):
            axr.text(1.17, 1.0, "false alarms" + chr(10) + "at 0.5", transform=axr.transAxes,
                     ha="left", va="bottom", fontsize=S.FONT_BASE - 1,
                     color=t["ink2"], clip_on=False)
        axr.set_xlabel("recall on DroneAudioSet drone clips")
        S.style_axis(axr, "x")
        axr.spines["left"].set_visible(False)
        plt.setp(axr.get_yticklabels(), visible=False)
        axr.set_title("Share of held-out drone clips caught", pad=20)
        keyr = [
            Line2D([], [], ls="none", marker="o", ms=S.MS + 1, color=ink2,
                   label="at 0.5"),
            Line2D([], [], ls="none", marker="o", ms=S.MS, mfc=t["surface"], mec=ink2,
                   mew=1.8, label="DADS-calibrated"),
        ]
        axr.legend(handles=keyr, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2,
                   borderaxespad=0.2, handletextpad=0.3, columnspacing=1.2,
                   fontsize=S.FONT_BASE - 0.5)

    # Subtitle is computed from the data, so it can never contradict the plot.
    ind_vals = [r["indist"] for r in order if S.finite(r.get("indist", float("nan")))]
    parts = []
    if ind_vals:
        parts.append(f"In-distribution (DADS, no recording shared between fit and test, but "
                     f"one collection, so optimistic) ROC-AUC spans "
                     f"{min(ind_vals):.2f}-{max(ind_vals):.2f}.")
    cnn = rows.get("mel_cnn", {})
    ours = [r for r in order if r["name"] != "mel_cnn" and S.finite(r.get("unseen", float("nan")))]
    if ours:
        best = max(ours, key=lambda r: r["unseen"])
        multi = len(meta.get("seeds", [])) > 1
        parts.append(f"On DroneAudioSet (held out on both classes) the best "
                     f"{'median ' if multi else ''}ranker is "
                     f"{S.display(best['name'])} at {best['unseen']:.2f}")
        if S.finite(cnn.get("unseen", float("nan"))):
            parts[-1] += f"; the upstream mel-CNN reaches {cnn['unseen']:.2f}"
        parts[-1] += "."
        drops = [r for r in ours if S.finite(r.get("indist", float("nan")))
                 and r["indist"] - r["unseen"] > 0.10]
        if drops:
            parts.append(f"{len(drops)} of {len(ours)} lose more than 0.10.")
    S.header(fig, "In-distribution scores flatter; held-out data is the real test",
             " ".join(parts))

    def _n(v):
        return str(int(v)) if S.finite(S.num(v)) else "?"

    ci_parts = []
    seeds = meta.get("seeds", [])
    npos, nneg, nrec = meta.get("das_n", (None, None, None))
    lead = ""
    if len(seeds) > 1:
        lead = (f"DroneAudioSet marks (ROC-AUC and recall, incl. mel-CNN) are the median over "
                f"{len(seeds)} training seeds ({S.seed_list(seeds)}), their lines the range "
                f"(min-max) over seeds, not a CI; n = {_n(npos)} drone + {_n(nneg)} "
                f"drone-free one-second windows. ")
    elif meta.get("das_ci"):
        ci_parts.append(f"DroneAudioSet {meta['das_ci']} (1 training seed), n = {_n(npos)} "
                        f"drone + {_n(nneg)} drone-free one-second windows")
    if meta.get("ind_ci"):
        npos, nneg = meta.get("ind_n", (None, None))
        ci_parts.append(f"in-distribution {meta['ind_ci']}, n = {_n(npos)} drone + "
                        f"{_n(nneg)} drone-free test clips")
    if ci_parts:
        ci_text = lead + "Lines on marks: " + "; ".join(ci_parts) + "."
    else:
        ci_text = lead or "Lines on marks: confidence interval where the run emits one."
    S.footnote(fig, f"{ci_text.rstrip()} Grey bar: drop from the in-distribution score to "
               "the most honest score available. DroneAudioSet is near-field and indoors with few "
               "airframes, so it does not replace a test on many different drone models. "
               "Recall is read together with the false-alarm rate at the same threshold.")
    if stamp or fixture:
        S.stamp(fig, stamp or "FIXTURE DATA - NOT A RESULT")
    S.save(fig, out, "honest_gap", theme_name)
    return True


def main() -> int:
    a = S.cli(__doc__.splitlines()[0])
    ok = [render(a.results, a.out, th, a.stamp) for th in S.themes(a.theme)]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
