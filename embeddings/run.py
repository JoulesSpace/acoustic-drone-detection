"""CLI for the frozen-embedding experiment.

    python -m embeddings.run extract --model cnn14_16k   # embeddings -> /cache/emb
    python -m embeddings.run bench                       # JSON -> benchmarks/results/embed
    python -m embeddings.run cost                        # ms per 1 s clip, size, FLOPs

Protocols (identical splits to the Rust bins, see data.py):

* xeval (optional) - fit on DADS split(0.5, seed 1); test a local folder of
               drone recordings (mounted at /xeval-pos, 1 s windows, 600 by
               stride) vs ESC-50 (10 classes x 40). Recall at 0.5. Runs only
               when that folder holds WAVs.
* heldoutdas - fit on DADS split(0.7, seed 1); threshold = best F1 on the DADS
               remainder; test DroneAudioSet windows (held out on both classes).
* heldout-local (optional) - same fit / calibration; test local drone
               recordings (`<dir>/<model>/*.wav`, mounted at /local) in 1 s
               windows vs ESC-50 (8 classes x 40). Runs only when that folder
               holds model sub-folders.

Head: StandardScaler + L2 logistic regression, C = 1.0 (sklearn default),
fixed up front; no hyper-parameter is picked on any test set. A C sweep is
written separately and labelled as a test-set sensitivity check.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone

import numpy as np

from . import data as D
from .metrics import best_f1_threshold, bootstrap_cis, confusion, roc_auc

CACHE = os.environ.get("EMBED_CACHE_DIR", "/cache")
DATA = os.environ.get("EMBED_DATA_DIR", "/data")
LOCAL = os.environ.get("EMBED_LOCAL_DIR", "/local")
XPOS = os.environ.get("EMBED_XEVAL_POS_DIR", "/xeval-pos")
OUT = os.environ.get("EMBED_OUT_DIR", "benchmarks/results/embed")

SETS = ["dads", "esc50", "das", "local", "xpos"]
# Sets every bench run needs; "local" and "xpos" are optional local folders.
REQUIRED_SETS = ["dads", "esc50", "das"]
N_BOOT = 1000
BOOT_SEED = 7


def load_set(name: str) -> list[D.Clip]:
    if name == "dads":
        return D.load_manifest(os.path.join(DATA, "dads"))
    if name == "xpos":
        return D.load_wav_folder(XPOS, 1, "pos", 600)
    if name == "esc50":
        return D.load_esc50(os.path.join(DATA, "esc50"), D.ESC50_ALL_NEG, 40)
    if name == "local":
        return D.load_model_dirs(LOCAL)
    if name == "das":
        return D.load_manifest(os.path.join(DATA, "droneaudioset"))
    raise ValueError(name)


def emb_path(model: str, s: str) -> str:
    return os.path.join(CACHE, "emb", model, f"{s}.npz")


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------

def cmd_extract(args):
    import torch

    from .models import load_encoder

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    for model in args.model:
        enc = load_encoder(model, device)
        for s in args.sets:
            p = emb_path(model, s)
            if os.path.exists(p) and not args.force:
                print(f"[{model}] {s}: cached")
                continue
            if s == "local" and not D.has_model_dirs(LOCAL):
                print(f"[{model}] local: no model sub-folders under {LOCAL}, skipped")
                continue
            if s == "xpos" and not D.has_wavs(XPOS):
                print(f"[{model}] xpos: no WAVs under {XPOS}, skipped")
                continue
            clips = load_set(s)
            for c in clips:
                if c.sr != D.TARGET_SR:
                    c.audio, c.sr = D.resample_rust(c.audio, c.sr), D.TARGET_SR
            t0 = time.time()
            emb = enc.embed([c.audio for c in clips])
            dt = time.time() - t0
            extra = {}
            if model == "clap":
                extra["zeroshot"] = enc.zero_shot(emb)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez_compressed(
                p, emb=emb.astype(np.float32), ids=np.array([c.id for c in clips]),
                labels=np.array([c.label for c in clips], dtype=np.int8),
                secs=np.array([len(c.audio) / c.sr for c in clips], dtype=np.float32),
                meta=np.array([json.dumps(c.meta) for c in clips]), **extra)
            print(f"[{model}] {s}: {len(clips)} clips, dim {emb.shape[1]}, {dt:.1f}s")
        del enc
        if device == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------

def load_emb(model: str, s: str) -> dict:
    z = np.load(emb_path(model, s))
    d = {k: z[k] for k in z.files}
    d["meta"] = [json.loads(m) for m in d["meta"]]
    if s == "dads":
        # Drop rows marked excluded in the manifest, also from older caches.
        drop = D.excluded_paths(os.path.join(DATA, "dads"))
        if drop:
            keep = [i for i, cid in enumerate(d["ids"]) if str(cid).split("|g=")[0] not in drop]
            d = sel(d, keep)
    return d


def sel(d: dict, idx) -> dict:
    idx = np.asarray(idx)
    return {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for k, v in d.items()}


def cat(*ds: dict) -> dict:
    out = {}
    for k in ds[0]:
        if isinstance(ds[0][k], np.ndarray):
            out[k] = np.concatenate([d[k] for d in ds])
        else:
            out[k] = sum((list(d[k]) for d in ds), [])
    return out


def fit_head(x, y, c=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(x, y)


def esc_subset(esc: dict, classes: list[str]) -> dict:
    return sel(esc, [i for i, m in enumerate(esc["meta"]) if m["category"] in classes])


def scorers(model: str, fit: dict):
    """Yield (approach_name, description, score_fn) for one model."""
    head = fit_head(fit["emb"], fit["labels"])
    yield (f"{model}_lr", f"frozen {model} embedding + logistic head (C=1)",
           lambda d: head.predict_proba(d["emb"])[:, 1])
    if model == "clap":
        yield ("clap_zeroshot", "CLAP zero-shot text prompts, no DADS training",
               lambda d: d["zeroshot"])


def rate(scores, labels, thr, cls):
    m = labels == cls
    return float((scores[m] >= thr).mean()) if m.any() else float("nan")


def ci_block(scores, labels, groups, thr, unit):
    return bootstrap_cis(scores, labels, groups, thr, N_BOOT, BOOT_SEED, unit)


def score_list(scores, labels):
    return [{"s": round(float(s), 5), "y": int(y)} for s, y in zip(scores, labels)]


def eval_xeval(model, dads, xpos, esc):
    fit_i, rest_i = D.stratified_split(list(dads["labels"]), 0.5, 1)
    fit, indist = sel(dads, fit_i), sel(dads, rest_i)
    test = cat(xpos, esc_subset(esc, D.XEVAL_NEG))
    y = test["labels"]
    rows = []
    for name, desc, fn in scorers(model, fit):
        s = fn(test)
        tp, fp, fn_, tn = confusion(s, y, 0.5)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn_, 1)
        thr_b, f1_b = best_f1_threshold(s, y)
        s_id = fn(indist)
        rows.append({
            "approach": name, "description": desc,
            "cross_roc_auc": roc_auc(s, y), "cross_recall": r, "cross_precision": p,
            "cross_f1": 2 * p * r / max(p + r, 1e-12), "cross_f1_best": f1_b,
            "cross_threshold_best": thr_b,
            "cross_accuracy": (tp + tn) / len(y),
            "cross_fpr": fp / max(fp + tn, 1),
            "indist_roc_auc": roc_auc(s_id, indist["labels"]),
            "ci": ci_block(s, y, np.arange(len(y)), 0.5, "clip"),
            "per_class_fpr": {c: rate(s[[m.get("category") == c for m in test["meta"]]],
                                      y[[m.get("category") == c for m in test["meta"]]], 0.5, 0)
                              for c in D.XEVAL_NEG},
            "scores": score_list(s, y),
        })
    return {"n_dads_train": len(fit_i), "n_dads_indist_test": len(rest_i),
            "n_cross_pos": int((y == 1).sum()), "n_cross_neg": int((y == 0).sum()),
            "experiment_a_cross_dataset": rows}


def calib_split(dads):
    fit_i, cal_i = D.stratified_split(list(dads["labels"]), 0.7, 1)
    return sel(dads, fit_i), sel(dads, cal_i)


def eval_heldout_local(model, dads, local, esc):
    fit, cal = calib_split(dads)
    test = cat(local, esc_subset(esc, D.LOCAL_NEG))
    y = test["labels"]
    groups = group_ids(test["ids"])
    rows = []
    for name, desc, fn in scorers(model, fit):
        thr, cal_f1 = best_f1_threshold(fn(cal), cal["labels"])
        s = fn(test)
        models = {}
        for sc, m, lab in zip(s, test["meta"], y):
            if lab == 1:
                models.setdefault(m["model"], []).append(sc)
        rows.append({
            "approach": name, "description": desc,
            "recall_unseen_fixed": rate(s, y, 0.5, 1),
            "recall_unseen_calibrated": rate(s, y, thr, 1),
            "dads_calibrated_threshold": thr, "dads_calib_f1": cal_f1,
            "roc_auc": roc_auc(s, y),
            "fpr_fixed": rate(s, y, 0.5, 0), "fpr_calibrated": rate(s, y, thr, 0),
            "ci": ci_block(s, y, groups, 0.5, "recording"),
            "ci_calibrated": ci_block(s, y, groups, thr, "recording"),
            "per_model": sorted(({"model": b, "n": len(v),
                                  "recall_fixed": float(np.mean(np.array(v) >= 0.5)),
                                  "recall_calibrated": float(np.mean(np.array(v) >= thr))}
                                 for b, v in models.items()),
                                key=lambda r: r["recall_calibrated"]),
            "scores": score_list(s, y),
        })
    return {"n_dads_fit": len(fit["labels"]), "n_dads_calib": len(cal["labels"]),
            "n_test_pos_clips": int((y == 1).sum()), "n_test_neg_clips": int((y == 0).sum()),
            "n_test_pos_models": len({m["model"] for m in local["meta"]}),
            "positives_held_out": True, "negatives_held_out": False, "approaches": rows}


def eval_heldoutdas(model, dads, das):
    fit, cal = calib_split(dads)
    y = das["labels"]
    groups = group_ids(das["ids"])
    cfg = np.array([i.split("/")[0] for i in das["ids"]])
    rows = []
    for name, desc, fn in scorers(model, fit):
        thr, cal_f1 = best_f1_threshold(fn(cal), cal["labels"])
        s = fn(das)
        sub = {}
        for c in ("drone-only", "drone-with-source"):
            m = (y == 0) | (cfg == c)
            sub[c] = roc_auc(s[m], y[m])
        rows.append({
            "approach": name, "description": desc,
            "roc_auc": roc_auc(s, y),
            "roc_auc_drone_only": sub["drone-only"],
            "roc_auc_drone_with_source": sub["drone-with-source"],
            "recall_fixed": rate(s, y, 0.5, 1), "fpr_fixed": rate(s, y, 0.5, 0),
            "dads_calibrated_threshold": thr, "dads_calib_f1": cal_f1,
            "recall_calibrated": rate(s, y, thr, 1), "fpr_calibrated": rate(s, y, thr, 0),
            "ci": ci_block(s, y, groups, 0.5, "recording"),
            "ci_calibrated": ci_block(s, y, groups, thr, "recording"),
            "per_config": {c: {"n": int((cfg == c).sum()),
                               "rate_fixed": float((s[cfg == c] >= 0.5).mean()),
                               "rate_calibrated": float((s[cfg == c] >= thr).mean())}
                           for c in sorted(set(cfg))},
            "scores": score_list(s, y),
        })
    return {"n_dads_fit": len(fit["labels"]), "n_dads_calib": len(cal["labels"]),
            "n_test": len(y), "n_test_pos": int((y == 1).sum()),
            "n_test_neg": int((y == 0).sum()), "n_test_recordings": int(groups.max() + 1),
            "positives_held_out": True, "negatives_held_out": True, "approaches": rows}


def group_ids(ids) -> np.ndarray:
    seen: dict[str, int] = {}
    return np.array([seen.setdefault(D.recording_key(str(i)), len(seen)) for i in ids])


def sensitivity(model, dads, esc, das, xpos=None, local=None):
    """Head C sweep. Uses test labels, so it is NOT a model-selection result."""
    out = []
    fit_x, _ = D.stratified_split(list(dads["labels"]), 0.5, 1)
    fit, _cal = calib_split(dads)
    tl = cat(local, esc_subset(esc, D.LOCAL_NEG)) if local is not None else None
    tx = cat(xpos, esc_subset(esc, D.XEVAL_NEG)) if xpos is not None else None
    for c in (0.001, 0.01, 0.1, 1.0, 10.0):
        hx = fit_head(sel(dads, fit_x)["emb"], sel(dads, fit_x)["labels"], c)
        h = fit_head(fit["emb"], fit["labels"], c)
        sd = h.predict_proba(das["emb"])[:, 1]
        row = {"C": c, "heldoutdas_auc": roc_auc(sd, das["labels"])}
        if tx is not None:
            row["xeval_auc"] = roc_auc(hx.predict_proba(tx["emb"])[:, 1], tx["labels"])
        if tl is not None:
            sl = h.predict_proba(tl["emb"])[:, 1]
            row["heldout_local_auc"] = roc_auc(sl, tl["labels"])
            row["heldout_local_recall_fixed"] = rate(sl, tl["labels"], 0.5, 1)
        out.append(row)
    return out


def run_meta(extra=None):
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=False).stdout.strip() or None
    except OSError:
        sha = None
    m = {"bin": "embeddings.run", "git_sha": sha, "utc": datetime.now(timezone.utc).isoformat(),
         "python": platform.python_version(), "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
         "split_seed": 1, "head": "StandardScaler + LogisticRegression(C=1.0, L2)"}
    dads = os.path.join(DATA, "dads")
    if os.path.exists(os.path.join(dads, "labels.csv")):
        m.update(D.manifest_exclusion(dads))
    else:
        m.update({"dads_excluded_reference_matches": None, "dads_rows_before_exclusion": None,
                  "dads_rows_after_exclusion": None})
    m.update(extra or {})
    return m


def write(name, obj):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print("wrote", p)


def cmd_eval(args):
    from .models import LICENCES

    allx, alll, alld, sens = [], [], [], {}
    for model in args.model:
        if not all(os.path.exists(emb_path(model, s)) for s in REQUIRED_SETS):
            print(f"[{model}] embeddings missing, skipping (run extract first)")
            continue
        e = {s: load_emb(model, s) for s in REQUIRED_SETS}
        has_local = os.path.exists(emb_path(model, "local"))
        if has_local:
            e["local"] = load_emb(model, "local")
        has_xpos = os.path.exists(emb_path(model, "xpos"))
        if has_xpos:
            e["xpos"] = load_emb(model, "xpos")
        d = eval_heldoutdas(model, e["dads"], e["das"])
        blocks = [d["approaches"]]
        if has_xpos:
            x = eval_xeval(model, e["dads"], e["xpos"], e["esc50"])
            blocks.append(x["experiment_a_cross_dataset"])
            allx.append(x)
        if has_local:
            h = eval_heldout_local(model, e["dads"], e["local"], e["esc50"])
            blocks.append(h["approaches"])
            alll.append(h)
        for blk in blocks:
            for r in blk:
                r["model_licence"] = LICENCES[model]
        alld.append(d)
        sens[model] = sensitivity(model, e["dads"], e["esc50"], e["das"], e.get("xpos"),
                                  e.get("local"))
        for rd in d["approaches"]:
            print(f"{rd['approach']:<18} das AUC {rd['roc_auc']:.3f} "
                  f"rec@.5 {rd['recall_fixed']:.3f} fpr@.5 {rd['fpr_fixed']:.3f} "
                  f"rec@cal {rd['recall_calibrated']:.3f} fpr@cal {rd['fpr_calibrated']:.3f}")
    if not alld:
        return

    def merge(parts, key):
        base = {k: v for k, v in parts[0].items() if k != key}
        base[key] = [r for p in parts for r in p[key]]
        return base

    if allx:
        write("xeval_embed.json", {
            "description": "Frozen pretrained embeddings + logistic head on the xeval protocol "
                           "(DADS split 0.5 seed 1 -> local drone folder + ESC-50). Same shape "
                           "as xeval.json.",
            **merge(allx, "experiment_a_cross_dataset"), "run_meta": run_meta()})
    write("heldoutdas_embed.json", {
        "description": "Frozen embeddings + logistic head on the heldoutdas protocol "
                       "(DADS 0.7 fit / calib -> DroneAudioSet). CIs resample recordings.",
        **merge(alld, "approaches"), "run_meta": run_meta()})
    if alll:
        write("heldout_local_embed.json", {
            "description": "Frozen embeddings + logistic head on the heldout-local protocol "
                           "(DADS 0.7 fit / calib -> local drone models + ESC-50). CIs "
                           "resample whole recordings.",
            **merge(alll, "approaches"), "run_meta": run_meta()})
    write("sensitivity_embed.json", {
        "description": "Head C sweep. Reads test labels: a sensitivity check, NOT model "
                       "selection. Headline numbers use C=1.0 fixed up front.",
        "by_model": sens, "run_meta": run_meta()})


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------

def cmd_cost(args):
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from .models import LICENCES, load_encoder

    rng = np.random.default_rng(0)
    clip = (0.1 * rng.standard_normal(16_000)).astype(np.float32)
    rows = []
    torch.set_num_threads(args.cpu_threads)
    for model in args.model:
        row = {"approach": f"{model}_lr", "model": model, "licence": LICENCES[model],
               "cpu_threads": args.cpu_threads}
        for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
            enc = load_encoder(model, device)
            row["params"] = enc.n_params()
            row["fp32_mb"] = enc.n_params() * 4 / 1e6
            n = args.iters if device == "cuda" else max(args.iters // 5, 5)
            for _ in range(3):
                enc.embed([clip])
            if device == "cuda":
                torch.cuda.synchronize()
            t = []
            for _ in range(n):
                t0 = time.perf_counter()
                enc.embed([clip])
                if device == "cuda":
                    torch.cuda.synchronize()
                t.append((time.perf_counter() - t0) * 1000)
            row[f"ms_per_1s_clip_{device}_median"] = float(np.median(t))
            row[f"ms_per_1s_clip_{device}_p90"] = float(np.percentile(t, 90))
            if device == "cpu":
                with FlopCounterMode(display=False) as fc:
                    enc.embed([clip])
                row["gflops_per_1s_clip"] = fc.get_total_flops() / 1e9
            del enc
        if torch.cuda.is_available():
            row["gpu"] = torch.cuda.get_device_name(0)
        rows.append(row)
        print(row)
    write("cost_embed.json", {
        "description": "Inference cost of the frozen encoders on one 1 s 16 kHz clip "
                       "(batch 1, includes resampling + front-end; the logistic head is "
                       "a single dot product and negligible). Model input pipelines pad "
                       "to their native length (AST 10.24 s, CLAP 10 s), so their cost "
                       "is per window regardless of clip length.",
        "rows": rows, "run_meta": run_meta()})


def main():
    from .models import MODELS

    ap = argparse.ArgumentParser(prog="embeddings.run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--model", nargs="+", default=MODELS, choices=MODELS)
    e.add_argument("--sets", nargs="+", default=SETS, choices=SETS)
    e.add_argument("--force", action="store_true")
    e.add_argument("--cpu", action="store_true")
    v = sub.add_parser("bench")
    v.add_argument("--model", nargs="+", default=MODELS, choices=MODELS)
    c = sub.add_parser("cost")
    c.add_argument("--model", nargs="+", default=MODELS, choices=MODELS)
    c.add_argument("--iters", type=int, default=50)
    c.add_argument("--cpu-threads", type=int, default=4)
    args = ap.parse_args()
    {"extract": cmd_extract, "bench": cmd_eval, "cost": cmd_cost}[args.cmd](args)


if __name__ == "__main__":
    main()
