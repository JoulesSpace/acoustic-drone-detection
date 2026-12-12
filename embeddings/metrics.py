"""Metrics with the same definitions as crates/drone-bench (metrics.rs, rigor.rs).

* ROC-AUC: Mann-Whitney U with tie-averaged ranks.
* best-F1 threshold: sweep distinct scores plus 0 and 1.0001, keep the first
  strict improvement, start from (0.5, 0.0).
* confusion: score >= threshold predicts drone.
* bootstrap CIs: cluster bootstrap, clusters resampled with replacement within
  each class, 95% percentile interval with linear interpolation. Same scheme as
  rigor::bootstrap_cis_grouped; the RNG differs, so CIs agree in distribution,
  not to the digit.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def roc_auc(s, y) -> float:
    s, y = np.asarray(s, dtype=np.float64), np.asarray(y)
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def confusion(s, y, thr):
    s, y = np.asarray(s), np.asarray(y)
    p = s >= thr
    return (int((p & (y == 1)).sum()), int((p & (y == 0)).sum()),
            int((~p & (y == 1)).sum()), int((~p & (y == 0)).sum()))


def best_f1_threshold(s, y) -> tuple[float, float]:
    s, y = np.asarray(s, dtype=np.float64), np.asarray(y)
    ts = np.unique(np.concatenate([s, [0.0, 1.0001]]))
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    n_pos = int((y == 1).sum())
    best = (0.5, 0.0)
    # tp(t) = positives with score >= t; use searchsorted on descending scores.
    cum_tp = np.concatenate([[0], np.cumsum(yy == 1)])
    cum_fp = np.concatenate([[0], np.cumsum(yy == 0)])
    neg_sorted = -ss  # ascending
    for t in ts:
        k = int(np.searchsorted(neg_sorted, -t, side="right"))  # count of s >= t
        tp, fp = int(cum_tp[k]), int(cum_fp[k])
        fn = n_pos - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


def _pct(v: list[float]) -> dict:
    if not v:
        return {"lo": float("nan"), "hi": float("nan")}
    v = np.sort(np.asarray(v))

    def at(q):
        pos = q * (len(v) - 1)
        i = int(np.floor(pos))
        j = min(i + 1, len(v) - 1)
        return float(v[i] + (v[j] - v[i]) * (pos - i))

    return {"lo": at(0.025), "hi": at(0.975)}


def bootstrap_cis(s, y, groups, thr, n_boot, seed, unit) -> dict:
    s, y, groups = np.asarray(s), np.asarray(y), np.asarray(groups)
    clusters = {0: [], 1: []}
    for g in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == g)
        clusters[int(y[idx[0]] == 1)].append(idx)
    rng = np.random.default_rng(seed)
    aucs, recs, f1s = [], [], []
    for _ in range(n_boot):
        parts = []
        for cls in (0, 1):
            cl = clusters[cls]
            if cl:
                parts.extend(cl[k] for k in rng.integers(0, len(cl), len(cl)))
        idx = np.concatenate(parts)
        ss, yy = s[idx], y[idx]
        a = roc_auc(ss, yy)
        if np.isfinite(a):
            aucs.append(a)
        tp, fp, fn, _ = confusion(ss, yy, thr)
        if tp + fn:
            recs.append(tp / (tp + fn))
        if 2 * tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return {"level": 0.95, "n_boot": n_boot, "seed": seed, "unit": unit,
            "n_units": len(clusters[0]) + len(clusters[1]), "threshold": float(thr),
            "roc_auc": _pct(aucs), "recall": _pct(recs), "f1": _pct(f1s)}
