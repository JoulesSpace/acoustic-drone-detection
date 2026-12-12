"""Side-by-side table: Rust bench JSON (xeval / heldoutdas / heldout_local) next to
the embedding JSON, plus the mel-CNN if its JSON is present.

    python -m embeddings.compare --rust benchmarks/results --embed benchmarks/results/embed

Writes `summary_embed.json` into the embed dir and prints a markdown table.
Only reads JSON; never re-scores anything.
"""

from __future__ import annotations

import argparse
import json
import os

BASELINES = ["hps", "sentry", "fusion", "physics_fused", "envelope_periodicity",
             "feature_fusion", "mfcc_lr"]


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _ci(row, *keys):
    for k in keys:
        c = row.get(k)
        if isinstance(c, dict):
            return c
    return None


def _fmt(v, ci=None, metric=None):
    if v is None:
        return "-"
    s = f"{v:.3f}"
    if ci and metric and isinstance(ci.get(metric), dict):
        lo, hi = ci[metric]["lo"], ci[metric]["hi"]
        if lo == lo and hi == hi:  # not NaN
            s += f" [{lo:.2f}-{hi:.2f}]"
    return s


def collect(rust_dir, embed_dir):
    rows: dict[str, dict] = {}

    def put(name, key, val):
        rows.setdefault(name, {})[key] = val

    for src, kind in ((rust_dir, "rust"), (embed_dir, "embed")):
        suffix = "" if kind == "rust" else "_embed"
        x = _load(os.path.join(src, f"xeval{suffix}.json"))
        if x:
            for r in x["experiment_a_cross_dataset"]:
                if kind == "rust" and r["approach"] not in BASELINES:
                    continue
                ci = _ci(r, "cross_ci", "ci")
                put(r["approach"], "xeval_auc", (r["cross_roc_auc"], ci))
                put(r["approach"], "xeval_recall", (r["cross_recall"], ci))
        h = _load(os.path.join(src, f"heldout_local{suffix}.json"))
        if h:
            for r in h["approaches"]:
                if kind == "rust" and r["approach"] not in BASELINES:
                    continue
                ci = _ci(r, "ci")
                cic = _ci(r, "ci_calibrated")
                put(r["approach"], "local_auc", (r["roc_auc"], ci))
                put(r["approach"], "local_recall_fixed", (r["recall_unseen_fixed"], ci))
                put(r["approach"], "local_recall_cal", (r["recall_unseen_calibrated"], cic))
        d = _load(os.path.join(src, f"heldoutdas{suffix}.json"))
        if d:
            for r in d["approaches"]:
                if kind == "rust" and r["approach"] not in BASELINES:
                    continue
                ci = _ci(r, "ci")
                cic = _ci(r, "ci_calibrated")
                put(r["approach"], "das_auc", (r["roc_auc"], ci))
                put(r["approach"], "das_recall_fixed", (r.get("recall_fixed"), ci))
                put(r["approach"], "das_fpr_fixed", (r.get("fpr_fixed"), None))
                put(r["approach"], "das_recall_cal", (r["recall_calibrated"], cic))
                put(r["approach"], "das_fpr_cal", (r.get("fpr_calibrated"), None))
    cnn = _load(os.path.join(embed_dir, "drone_cnn_cpu.json")) or _load(
        os.path.join(rust_dir, "cnn.json"))
    if cnn and cnn.get("heldoutdas"):
        u = cnn["heldoutdas"]
        put("mel_cnn (drone-cnn)", "das_auc", (u.get("roc_auc"), None))
        put("mel_cnn (drone-cnn)", "das_recall_fixed", (u.get("recall_fixed"), None))
        put("mel_cnn (drone-cnn)", "das_fpr_fixed", (u.get("fpr_fixed"), None))
        put("mel_cnn (drone-cnn)", "das_recall_cal", (u.get("recall_calibrated"), None))
        put("mel_cnn (drone-cnn)", "das_fpr_cal", (u.get("fpr_calibrated"), None))
    if cnn and cnn.get("heldout_local"):
        u = cnn["heldout_local"]
        put("mel_cnn (drone-cnn)", "local_auc", (u.get("roc_auc"), None))
        put("mel_cnn (drone-cnn)", "local_recall_fixed", (u.get("recall_unseen_fixed"), None))
        put("mel_cnn (drone-cnn)", "local_recall_cal", (u.get("recall_unseen_calibrated"), None))
    return rows


COLS = [("xeval_auc", "roc_auc", "xeval AUC"), ("xeval_recall", "recall", "xeval rec@0.5"),
        ("das_auc", "roc_auc", "DAS AUC"), ("das_recall_fixed", "recall", "DAS rec@0.5"),
        ("das_fpr_fixed", None, "DAS FPR@0.5"), ("das_recall_cal", "recall", "DAS rec@cal"),
        ("das_fpr_cal", None, "DAS FPR@cal"), ("local_auc", "roc_auc", "local AUC"),
        ("local_recall_fixed", "recall", "local rec@0.5"),
        ("local_recall_cal", "recall", "local rec@cal")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust", default="benchmarks/results")
    ap.add_argument("--embed", default="benchmarks/results/embed")
    a = ap.parse_args()
    rows = collect(a.rust, a.embed)
    print("| approach | " + " | ".join(c[2] for c in COLS) + " |")
    print("|---" * (len(COLS) + 1) + "|")
    for name, r in rows.items():
        cells = [_fmt(*(r[k] if k in r else (None, None)), metric=m) for k, m, _ in COLS]
        print(f"| {name} | " + " | ".join(cells) + " |")
    out = {name: {k: {"value": v[0], "ci": v[1]} for k, v in r.items()} for name, r in rows.items()}
    with open(os.path.join(a.embed, "summary_embed.json"), "w") as f:
        json.dump({"description": "Rust baselines vs frozen-embedding heads, same protocols. "
                                  "CIs: 95% bootstrap (clip-level for xeval, recording-level "
                                  "for heldoutdas / heldout_local).", "rows": out}, f, indent=1)


if __name__ == "__main__":
    main()
