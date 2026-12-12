#!/usr/bin/env python3
"""Detector accuracy vs sample rate and vs bit depth (``ratesweep.json``).

Two panels on one shared ROC-AUC axis (same metric, same scale):

  * left  - sample rate; the native 16 kHz rate is marked, since higher rates
            can only test pipeline behaviour, not add signal
  * right - bit depth, fewer bits (cheaper ADC) to the right

Each detector wears its fixed approach colour and is direct-labelled at the
cheap end. A 95% band is drawn when the rows carry a ``roc_auc_ci`` (or
``roc_auc_lo``/``_hi``) field; without one the lines stand alone.

Output: ``ratesweep.png`` / ``.svg``.
"""
from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt

import style as S

METRIC = "roc_auc"


def _by_detector(rows, x_key):
    series: dict[str, list[tuple[float, float, tuple | None]]] = {}
    for r in rows:
        if r.get("detector") is None or r.get(x_key) is None:
            continue
        series.setdefault(r["detector"], []).append(
            (float(r[x_key]), S.num(r.get(METRIC)), S.get_ci(r, METRIC, "ci")))
    for d in series:
        series[d].sort(key=lambda t: t[0])
    return series


def _draw(ax, series, label_at_min_x: bool):
    t = S.theme()
    labels = []
    for det in sorted(series, key=S.is_highlight):
        pts = series[det]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        col = S.color(det)
        cis = [p[2] for p in pts]
        if all(cis):
            ax.fill_between(xs, [c[0] for c in cis], [c[1] for c in cis], color=col,
                            alpha=t["band_alpha"], lw=0, zorder=2)
        hl = S.is_highlight(det)
        ax.plot(xs, ys, color=col, lw=S.LW if hl else S.LW_CONTEXT + 0.4, marker="o",
                ms=S.MS - 2, mec=t["surface"], mew=1.0, zorder=4 if hl else 3)
        i = 0 if label_at_min_x else -1
        labels.append((S.display(det), xs[i], ys[i], col))
    return labels


def render(results: pathlib.Path, out: pathlib.Path, theme_name: str, stamp=None) -> bool:
    data = S.load_json(results / "ratesweep.json")
    if not isinstance(data, dict):
        print("ratesweep: no ratesweep.json - skipped (run the `ratesweep` binary)")
        return False
    t = S.apply(theme_name)
    native = data.get("native_sample_rate", 16000)
    rate_s = _by_detector(data.get("rate_sweep", []), "rate_hz")
    bit_s = _by_detector(data.get("bit_sweep", []), "bits")

    fig = plt.figure(figsize=(11.0, 5.4))
    gs = fig.add_gridspec(1, 2, wspace=0.42, left=0.065, right=0.87, top=0.8, bottom=0.13)
    axl = fig.add_subplot(gs[0, 0])
    axr = fig.add_subplot(gs[0, 1], sharey=axl)

    # left: rate, cheap end (lowest rate) on the left -> label at the right end
    lab_l = _draw(axl, rate_s, label_at_min_x=False)
    axl.set_xscale("log")
    rates = sorted({x for s in rate_s.values() for x, *_ in s})
    axl.set_xticks(rates)
    axl.set_xticklabels([f"{r / 1000:.3g}k" for r in rates])
    axl.minorticks_off()
    axl.axvline(native, color=t["ink2"], lw=0.9, ls=(0, (3, 3)), zorder=1)
    axl.text(native, 1.0, f" native {native / 1000:g} kHz", transform=axl.get_xaxis_transform(),
             color=t["ink2"], fontsize=S.FONT_NOTE, ha="left", va="top")
    axl.set_xlabel("sample rate (Hz, log scale); above native adds no signal")
    axl.set_ylabel("ROC-AUC")
    axl.set_title("Accuracy vs sample rate")
    S.style_axis(axl)

    lab_r = _draw(axr, bit_s, label_at_min_x=True)
    bits = sorted({x for s in bit_s.values() for x, *_ in s})
    axr.set_xticks(bits)
    axr.invert_xaxis()  # fewer bits (cheaper ADC) to the right
    axr.set_xlabel("ADC bit depth: fewer bits (cheaper) to the right")
    axr.set_title("Accuracy vs bit depth")
    S.style_axis(axr)

    lo = min((y for s in list(rate_s.values()) + list(bit_s.values()) for _, y, _ in s),
             default=0.5)
    axl.set_ylim(max(0.0, lo - 0.03), 1.005)

    # Takeaway: how many detectors stay within 0.01 ROC-AUC of the native
    # 16 kHz / 16 bit point at the cheapest rate and bit depth tested.
    title = "How cheap can the microphone be? Accuracy vs sample rate and bit depth"
    dets = sorted(set(rate_s) & set(bit_s))
    if dets:
        lo_rate = min(x for s_ in rate_s.values() for x, *_ in s_)
        lo_bits = min(x for s_ in bit_s.values() for x, *_ in s_)
        top_bits = max(x for s_ in bit_s.values() for x, *_ in s_)

        def at(series, d, x):
            return next((y for xx, y, _ in series.get(d, []) if xx == x), float("nan"))

        def drop(d):
            return max(at(rate_s, d, native) - at(rate_s, d, lo_rate),
                       at(bit_s, d, top_bits) - at(bit_s, d, lo_bits))

        ok = [d for d in dets if S.finite(drop(d)) and drop(d) <= 0.01]
        if ok:
            title = (f"{len(ok)} of {len(dets)} detectors lose at most 0.01 ROC-AUC at "
                     f"{lo_rate / 1000:g} kHz or {lo_bits:g} bits")
    unit = next((r.get("ci", {}).get("unit") for r in data.get("rate_sweep", [])
                 if isinstance(r.get("ci"), dict)), None)
    split = ("split by clip, not by recording, so levels are more optimistic than the "
             "README table; read the trends" if unit == "clip" else "same split as the README")
    S.header(fig, title,
             "ROC-AUC on DADS vs resampled rate and re-quantized bit depth (fixed "
             f"1024-sample frame), {split}.")
    has_ci = any(p[2] for s in list(rate_s.values()) + list(bit_s.values()) for p in s)
    first = next((r for r in data.get("rate_sweep", []) if isinstance(r, dict)), None)
    desc = S.ci_desc(first)
    n = data.get("n_test")
    S.footnote(fig, (f"Bands: {desc}" if desc else "Bands: 95% interval from the run's CI "
                     "fields") + (f", n = {n} test clips." if n else ".") if has_ci else
               "No CI fields in this run: lines show point estimates only.")
    # Spread the end labels last, after header/footnote have placed the axes.
    S.end_labels(axl, lab_l, min_gap_pt=13.5)
    S.end_labels(axr, lab_r, min_gap_pt=13.5)
    if stamp or S.is_fixture(data):
        S.stamp(fig, stamp or "FIXTURE DATA - NOT A RESULT")
    S.save(fig, out, "ratesweep", theme_name)
    return True


def main() -> int:
    a = S.cli(__doc__.splitlines()[0])
    ok = [render(a.results, a.out, th, a.stamp) for th in S.themes(a.theme)]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
