#!/usr/bin/env python3
"""Detector robustness vs additive-noise SNR.

Reads ``results/snr_<level>/<approach>.json`` (``drone-bench --snr <level>
--out-dir results/snr_<level>`` at several SNRs, plus ``snr_clean`` without
added noise) and draws ROC-AUC as a function of SNR. (A calibrated-F1
variant used to be drawn too; it picked the best threshold per condition on the
test clips, so it showed the same separability as ROC-AUC with an oracle
threshold, and was dropped.)

Design: noise gets worse to the right (clean at the left edge), so the
degradation reads left to right and the line ends - where approaches differ
most - carry direct labels. Highlight approaches wear their fixed colour with a
95% band (the run's recording-grouped CI, else a stratified bootstrap of the
per-clip scores); context approaches are thin grey lines.

Output: ``robustness_roc.png`` (+ ``.svg``).
"""
from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt

import style as S

CLEAN_X = 40.0  # pseudo-SNR at which "clean" is drawn


def load(results: pathlib.Path) -> dict[str, list[tuple[float, dict]]]:
    series: dict[str, list[tuple[float, dict]]] = {}
    for d in sorted(results.glob("snr_*")):
        if not d.is_dir():
            continue
        tag = d.name[len("snr_"):]
        try:
            snr = CLEAN_X if tag == "clean" else float(tag)
        except ValueError:
            continue
        for jf in d.glob("*.json"):
            data = S.load_json(jf)
            if isinstance(data, dict) and "approach" in data:
                series.setdefault(data["approach"], []).append((snr, data))
    for a in series:
        series[a].sort(key=lambda t: -t[0])
    return series


def plot_metric(series, key, ylabel, title, subtitle, name, out, th, stamp):
    t = S.apply(th)
    fig = plt.figure(figsize=(9.0, 5.6))
    ax = fig.add_axes([0.08, 0.19, 0.7, 0.62])
    labels = []
    order = sorted(series, key=lambda a: S.is_highlight(a))
    # One band only (overlapping bands turn to mud): the best highlighted
    # approach at the noisiest condition, the one the reader will look at.
    noisiest = {a: items[-1] for a, items in series.items()}
    banded = max((a for a in series if S.is_highlight(a)),
                 key=lambda a: S.num(noisiest[a][1].get(key), -1), default=None)
    levels = sorted({snr for items in series.values() for snr, _ in items}, reverse=True)
    pos = {snr: i for i, snr in enumerate(levels)}  # ordinal: equal spacing per level
    for a in order:
        items = series[a]
        xs = [pos[snr] for snr, _ in items]
        ys = [S.num(m.get(key)) for _, m in items]
        col = S.color(a)
        hl = S.is_highlight(a)
        if hl and a == banded:
            cis = [S.ci_or_bootstrap(m, key) if key == "roc_auc" else S.get_ci(m, key)
                   for _, m in items]
            if all(cis):
                ax.fill_between(xs, [c[0] for c in cis], [c[1] for c in cis],
                                color=col, alpha=t["band_alpha"], lw=0, zorder=2)
        if hl:
            ax.plot(xs, ys, color=col, lw=S.LW, marker="o", ms=S.MS - 2,
                    mec=t["surface"], mew=1.0, zorder=4)
        else:
            ax.plot(xs, ys, color=t["grey"], lw=S.LW_CONTEXT, marker="o", ms=3, zorder=3)
        labels.append((S.display(a), xs[-1], ys[-1], col))
    ax.set_xlim(-0.25, len(levels) - 0.75)  # worse noise to the right
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(["clean" if x == CLEAN_X else f"{x:g}" for x in levels])
    ax.set_xlabel("signal-to-noise ratio of the test clips (dB): noisier to the right")
    ax.set_ylabel(ylabel)
    S.style_axis(ax)
    S.header(fig, title, subtitle)
    first = next(iter(series.values()))[0][1]
    desc = S.ci_desc(first) if key == "roc_auc" else None
    who = f" ({S.display(banded)}, best at the noisiest level)" if banded else ""
    band = (f"Band{who}: {desc}" if desc else
            f"Band{who}: 95% interval, stratified bootstrap of per-clip scores")
    S.footnote(fig, f"{band}, n = {first.get('n_pos', '?')} drone + "
               f"{first.get('n_neg', '?')} drone-free test clips per condition (DADS test "
               "split, grouped by recording, same collection). Grey = baselines and "
               "template matchers.")
    # Spread the end labels last: header/footnote can move the axes, which would
    # squeeze label gaps computed earlier.
    S.end_labels(ax, labels, min_gap_pt=13.5)
    if stamp:
        S.stamp(fig, stamp)
    S.save(fig, out, name, th)


def render(results: pathlib.Path, out: pathlib.Path, theme_name: str, stamp=None) -> bool:
    series = load(results)
    if not series:
        print("robustness: no snr_* result dirs - skipped (run the SNR sweep)")
        return False
    title, sub = "Robustness to noise: ROC-AUC vs SNR", ""
    worst = min((snr for items in series.values() for snr, _ in items), default=None)
    if worst is not None and worst != CLEAN_X:
        end = {a: S.num(dict(items).get(worst, {}).get("roc_auc")) for a, items in series.items()}
        end = {a: v for a, v in end.items() if S.finite(v)}
        keep = [a for a, v in end.items() if v >= 0.95]
        fall = sorted((a for a, v in end.items() if v < 0.70), key=lambda a: end[a])
        title = (f"At {worst:g} dB SNR, {len(keep)} of {len(end)} detectors keep "
                 "ROC-AUC at or above 0.95")
        if fall:
            sub = ("Template matchers collapse: " if all("template" in a for a in fall)
                   else "Collapse: ")
            sub += ", ".join(f"{S.display(a)} {end[a]:.2f}" for a in fall) + ". "
    sub += "White noise added to the test clips only; models trained clean."
    plot_metric(series, "roc_auc", "ROC-AUC", title, sub, "robustness_roc", out,
                theme_name, stamp)
    return True


def main() -> int:
    a = S.cli(__doc__.splitlines()[0])
    ok = [render(a.results, a.out, th, a.stamp) for th in S.themes(a.theme)]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
