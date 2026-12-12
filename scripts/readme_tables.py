#!/usr/bin/env python3
"""Rewrite the generated result blocks in README.md from benchmarks/results/*.json.

Every number in the README's result sections comes from here, never from hand
typing. The script replaces the text between marker pairs and leaves the rest
of the README alone:

    <!-- headline:start --> ... <!-- headline:end -->   bullets under "Results at a glance"
    <!-- results:start -->  ... <!-- results:end -->    the detection benchmark table

Inputs (all optional; a missing file leaves its column as "-", and with no
held-out result at all the blocks say how to produce one):

    <approach>.json             main drone-bench bin: in-distribution ROC-AUC, ms per clip
    seeds/heldoutdas_s<N>.json  the held-out test (DroneAudioSet, both classes outside
                                DADS), one file per training seed N
    seeds/cnn_s<N>.json         upstream mel-CNN baseline (in-distribution + heldoutdas),
                                one file per training seed N
    heldoutdas.json, cnn.json   single-run fallback when seeds/ holds no file
    xeval.json                  optional local cross-dataset run (extra column)
    heldout_local.json          optional local run on unseen drone models (extra column)

Training seed moves the held-out numbers far more than the per-recording
bootstrap CI shows, so with several seeds the DroneAudioSet columns report the
median over seeds, the AUC bracket is the range (min-max) over seeds, and rows
are ranked by the median AUC. With a single seed the bracket falls back to the
95% bootstrap CI over test recordings and the footnote says "1 seed".

Recall is always printed together with the false-alarm rate at the same
threshold (with several seeds both are medians, taken separately). Stdlib only.

    python3 scripts/readme_tables.py                 # rewrite README.md in place
    python3 scripts/readme_tables.py --check         # exit 1 if README.md is stale
    python3 scripts/readme_tables.py --results DIR --readme FILE
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
BLOCKS = ("headline", "results")
HOWTO = ("No held-out results yet: run `scripts/run_all_benchmarks.sh`, then "
         "`python3 scripts/readme_tables.py`.")
SEED_MOVE = 0.02  # an AUC range over seeds wider than this counts as "moved"
DAS_CAVEAT = ("DroneAudioSet is near-field and indoors with few airframes, so it does "
              "not replace a test on many different drone models.")


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load(path: pathlib.Path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def ok(x) -> bool:
    return isinstance(x, float) and math.isfinite(x)


def ci(block, metric: str):
    """(lo, hi) from a drone-bench `MetricCis` object, or None."""
    if not isinstance(block, dict) or not isinstance(block.get(metric), dict):
        return None
    lo, hi = num(block[metric].get("lo")), num(block[metric].get("hi"))
    return (lo, hi) if ok(lo) and ok(hi) else None


def seed_runs(results: pathlib.Path, stem: str) -> list[tuple[int | None, dict]]:
    """[(seed, doc)] from ``results/seeds/<stem>_s<N>.json``, sorted by seed.

    Falls back to the single ``results/<stem>.json`` (seed read from its
    run_meta) when the seeds folder holds no file for ``stem``.
    """
    runs = []
    folder = results / "seeds"
    if folder.is_dir():
        for p in folder.glob(f"{stem}_s*.json"):
            m = re.fullmatch(rf"{re.escape(stem)}_s(\d+)\.json", p.name)
            d = load(p) if m else None
            if isinstance(d, dict):
                runs.append((int(m.group(1)), d))
    if runs:
        return sorted(runs, key=lambda r: r[0])
    d = load(results / f"{stem}.json")
    if not isinstance(d, dict):
        return []
    s = num(((d.get("run_meta") or {}).get("seed")))
    return [(int(s) if ok(s) else None, d)]


def spread(values) -> tuple[float, float, float]:
    """(median, min, max) of the finite values, NaNs when there are none."""
    v = [x for x in values if ok(x)]
    if not v:
        return math.nan, math.nan, math.nan
    return statistics.median(v), min(v), max(v)


def source_label(results: pathlib.Path) -> str:
    try:
        return results.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return "a local results folder"


def fill_heldout(r: dict, runs: list[dict]) -> None:
    """DroneAudioSet fields of a table row from one approach's per-seed results:
    medians, plus the AUC and calibrated-recall ranges over seeds."""
    r["das"], lo, hi = spread(num(a.get("roc_auc")) for a in runs)
    r["das_range"] = (lo, hi) if ok(lo) else None
    for key, src in (("rec_fixed", "recall_fixed"), ("fa_fixed", "fpr_fixed"),
                     ("rec_cal", "recall_calibrated"), ("fa_cal", "fpr_calibrated")):
        med, lo, hi = spread(num(a.get(src)) for a in runs)
        r[key] = med
        r[key + "_range"] = (lo, hi) if ok(lo) else None


def commits(runs: list[tuple[int | None, dict]]) -> dict[str, list[int | None]]:
    """Short commit -> the seeds run at it, in order of first appearance."""
    out: dict[str, list[int | None]] = {}
    for seed, doc in runs:
        seeds = out.setdefault(run_commit(doc), [])
        if seed not in seeds:
            seeds.append(seed)
    return out


def collect(results: pathlib.Path) -> dict:
    rows: dict[str, dict] = {}

    def row(name: str) -> dict:
        return rows.setdefault(name, {"name": name})

    for p in sorted(results.glob("*.json")):
        d = load(p)
        if isinstance(d, dict) and "approach" in d and "roc_auc" in d and "run_meta" in d:
            r = row(d["approach"])
            r["indist"] = num(d.get("roc_auc"))
            r["ms"] = num(d.get("mean_infer_ms"))

    xe = load(results / "xeval.json")
    if isinstance(xe, dict):
        for a in xe.get("experiment_a_cross_dataset", []):
            r = row(a["approach"])
            r["xeval"] = num(a.get("cross_roc_auc"))
            if not ok(r.get("indist", math.nan)):
                r["indist"] = num(a.get("indist_roc_auc"))

    das_runs = seed_runs(results, "heldoutdas")
    das = das_runs[0][1] if das_runs else None
    per: dict[str, list[dict]] = {}
    for _, doc in das_runs:
        for a in doc.get("approaches", []):
            per.setdefault(a["approach"], []).append(a)
    for name, runs in per.items():
        r = row(name)
        fill_heldout(r, runs)
        r["das_ci"] = ci(runs[0].get("ci"), "roc_auc") if len(das_runs) == 1 else None
        if not ok(r.get("ms", math.nan)):
            r["ms"] = spread(num(a.get("mean_infer_ms")) for a in runs)[0]

    loc = load(results / "heldout_local.json")
    if isinstance(loc, dict):
        for a in loc.get("approaches", []):
            r = row(a["approach"])
            r["local"] = num(a.get("roc_auc"))
            r["local_ci"] = ci(a.get("ci"), "roc_auc")

    cnn_runs = seed_runs(results, "cnn")
    cnn_row = None
    if cnn_runs:
        docs = [d for _, d in cnn_runs]
        cnn_row = {"name": "mel-CNN (upstream baseline)", "label": True,
                   "indist": spread(num((d.get("in_distribution") or {}).get("roc_auc"))
                                    for d in docs)[0],
                   "local": spread(num((d.get("heldout_local") or {}).get("roc_auc"))
                                   for d in docs)[0]}
        held = [d.get("heldoutdas") for d in docs if d.get("heldoutdas")]
        if held:
            fill_heldout(cnn_row, held)

    docs = [d for _, d in das_runs + cnn_runs]
    fixture = any(isinstance(d, dict) and d.get("_fixture") for d in (xe, loc, *docs))
    return {"rows": rows, "cnn": cnn_row, "fixture": fixture, "source": source_label(results),
            "das": das,
            "seeds": [s for s, _ in das_runs],
            "commits": commits(das_runs + cnn_runs),
            "has_local": isinstance(loc, dict) and bool(loc.get("approaches")),
            "has_xeval": isinstance(xe, dict) and bool(xe.get("experiment_a_cross_dataset")),
            "xeval": xe if isinstance(xe, dict) else None}


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------

def f3(x) -> str:
    return f"{x:.3f}" if ok(x) else "-"


def f2(x) -> str:
    return f"{x:.2f}" if ok(x) else "-"


def pct(x) -> str:
    return f"{x:.0%}" if ok(x) else "-"


def auc_ci(v, c, digits: int = 2) -> str:
    if not ok(v):
        return "-"
    return f"{v:.3f} [{c[0]:.{digits}f}-{c[1]:.{digits}f}]" if c else f"{v:.3f}"


def rec_fa(rec, fa) -> str:
    """Recall is only ever shown next to its false-alarm rate."""
    if not ok(rec):
        return "-"
    return f"{rec:.2f} @ {pct(fa)}" if ok(fa) else f"{rec:.2f} @ n/a"


def seed_list(seeds) -> str:
    """'1-5' for a contiguous run, else '1, 3, 7'."""
    s = sorted(x for x in seeds if x is not None)
    if not s:
        return "?"
    if len(s) > 2 and s == list(range(s[0], s[-1] + 1)):
        return f"{s[0]}-{s[-1]}"
    return ", ".join(str(x) for x in s)


def n_seeds(data: dict) -> str:
    n = len(data["seeds"])
    return f"{n} seed" if n == 1 else f"{n} training seeds"


def commit_text(data: dict) -> str:
    cs = data["commits"]
    if len(cs) <= 1:
        return f"commit `{next(iter(cs), 'unknown')}`"
    parts = []
    for c, seeds in cs.items():
        word = "seed" if len(seeds) == 1 else "seeds"
        parts.append(f"`{c}` ({word} {seed_list(seeds)})")
    return "commits " + ", ".join(parts[:-1]) + " and " + parts[-1]


def run_commit(doc) -> str:
    meta = (doc or {}).get("run_meta") or {}
    c = str(meta.get("git_commit") or "unknown")
    return c[:7] if c != "unknown" else c


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------

def table(data: dict) -> str:
    rows = list(data["rows"].values())
    if not data["das"]:
        return HOWTO
    rows.sort(key=lambda r: (0 if ok(r.get("das", math.nan)) else 1,
                             -(r.get("das") if ok(r.get("das", math.nan)) else 0.0),
                             r["name"]))
    cols = ["approach", "in-dist AUC"]
    if data["has_xeval"]:
        cols.append("local cross-dataset AUC")
    multi = len(data["seeds"]) > 1
    if multi:
        cols += ["DroneAudioSet AUC median [range over seeds]",
                 "DroneAudioSet recall @ false alarms (0.5), median",
                 "DroneAudioSet recall @ false alarms (DADS threshold), median"]
    else:
        cols += ["DroneAudioSet AUC [95% CI]",
                 "DroneAudioSet recall @ false alarms (0.5)",
                 "DroneAudioSet recall @ false alarms (DADS threshold)"]
    if data["has_local"]:
        cols.append("local unseen models AUC [95% CI]")
    cols.append("ms / clip")
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]

    def line(r, label):
        cells = [label, f3(r.get("indist", math.nan))]
        if data["has_xeval"]:
            cells.append(f3(r.get("xeval", math.nan)))
        bracket = r.get("das_range") if multi else r.get("das_ci")
        cells += [auc_ci(r.get("das", math.nan), bracket, 3 if multi else 2),
                 rec_fa(r.get("rec_fixed", math.nan), r.get("fa_fixed", math.nan)),
                 rec_fa(r.get("rec_cal", math.nan), r.get("fa_cal", math.nan))]
        if data["has_local"]:
            cells.append(auc_ci(r.get("local", math.nan), r.get("local_ci")))
        cells.append(f2(r.get("ms", math.nan)))
        return "| " + " | ".join(cells) + " |"

    for r in rows:
        out.append(line(r, f"`{r['name']}`"))
    if data["cnn"]:
        out.append(line(data["cnn"], data["cnn"]["name"]))
    out.append("")
    gen = f"Generated by `scripts/readme_tables.py` from {data['source']}"
    if multi:
        note = (f"{gen}. DroneAudioSet columns: {n_seeds(data)} ({seed_list(data['seeds'])}) "
                f"of heldoutdas and drone-cnn, run at {commit_text(data)}. The AUC is the "
                f"median over seeds and the bracket is its range (min-max) over training "
                f"seeds, not a confidence interval; recall and false-alarm rate are medians "
                f"over seeds, taken separately. Rows are ranked by the median AUC. "
                f"In-distribution AUC and ms / clip come from one drone-bench run (mel-CNN: "
                f"median over its seeds).")
    else:
        note = (f"{gen} (heldoutdas run at commit `{run_commit(data['das'])}`, 1 seed). "
                f"The bracket is the "
                f"95% bootstrap CI over test recordings; it does not include the variance "
                f"between training seeds.")
    out.append(f"<sub>{note} {DAS_CAVEAT}</sub>")
    return "\n".join(out)


def headline(data: dict) -> str:
    rows = list(data["rows"].values())
    das = data["das"]
    if not das:
        return f"- {HOWTO}"
    bullets = []
    ind = [r["indist"] for r in rows if ok(r.get("indist", math.nan))]
    if ind:
        bullets.append(
            f"- **In-distribution scores flatter.** On a split of the training dataset "
            f"(DADS, with no recording shared between fit and test) the {len(ind)} detectors "
            f"score ROC-AUC {min(ind):.2f}-{max(ind):.2f}. Training and test still come from "
            f"one collection, so these numbers are optimistic and are not what a deployment sees.")
    xe = [r for r in rows if ok(r.get("xeval", math.nan))]
    if xe:
        b = max(xe, key=lambda r: r["xeval"])
        bullets.append(
            f"- **Cross-dataset drops.** Trained on DADS and tested on a local cross-dataset "
            f"set (local drone recordings vs ESC-50 confusers), the best ranker keeps ROC-AUC "
            f"{b['xeval']:.2f} (`{b['name']}`). ESC-50 is inside the DADS merge, so this "
            f"is still optimistic.")
    held = [r for r in rows if ok(r.get("das", math.nan))]
    if held:
        multi = len(data["seeds"]) > 1
        b = max(held, key=lambda r: r["das"])
        if multi and b.get("das_range"):
            lo, hi = b["das_range"]
            best = (f"the best median ranker is `{b['name']}` at ROC-AUC {b['das']:.3f} "
                    f"({lo:.3f}-{hi:.3f} over {n_seeds(data)})")
        else:
            c = b.get("das_ci")
            cis = f" [{c[0]:.2f}-{c[1]:.2f}]" if c else ""
            best = f"the best ranker reaches ROC-AUC {b['das']:.3f}{cis} (`{b['name']}`, 1 seed)"
        n_pos, n_neg = num(das.get("n_test_pos")), num(das.get("n_test_neg"))
        n_pos = int(n_pos) if ok(n_pos) else "?"
        n_neg = int(n_neg) if ok(n_neg) else "?"
        n_rec = num(das.get("n_test_recordings"))
        recs = f" from {int(n_rec)} recordings" if ok(n_rec) else ""
        bullets.append(
            f"- **The held-out test is DroneAudioSet.** With both classes outside DADS "
            f"({n_pos} drone + {n_neg} drone-free one-second windows{recs}) {best}. "
            f"{DAS_CAVEAT}")
        moving = [r for r in held if r.get("das_range")]
        if multi and moving:
            def width(r):
                return r["das_range"][1] - r["das_range"][0]
            w = max(moving, key=width)
            big = [r for r in moving if width(r) > SEED_MOVE]
            bullets.append(
                f"- **Training seed moves the held-out results.** Over {n_seeds(data)}, "
                f"{len(big)} of {len(moving)} detectors move their DroneAudioSet ROC-AUC by "
                f"more than {SEED_MOVE:.2f}, up to {width(w):.2f} (`{w['name']}`: "
                f"{w['das_range'][0]:.3f}-{w['das_range'][1]:.3f}). The per-recording "
                f"bootstrap CI does not include this, so rankings closer than the seed "
                f"range are not resolved.")
        cal = [r for r in held if ok(r.get("rec_cal", math.nan)) and ok(r.get("fa_cal", math.nan))]
        def worst_fa(r):
            # With several seeds a detector qualifies only if every seed stays
            # at or below 10% false alarms, not just the median.
            fr = r.get("fa_cal_range")
            return fr[1] if multi and fr else r["fa_cal"]

        low_fa = [r for r in cal if worst_fa(r) <= 0.10]
        if low_fa:
            b = max(low_fa, key=lambda r: (r["rec_cal"], -r["fa_cal"]))
            rr = b.get("rec_cal_range")
            if multi and rr:
                which = (f"(`{b['name']}`, median over seeds; recall {rr[0]:.2f}-"
                         f"{rr[1]:.2f}, false alarms at most {pct(worst_fa(b))} on every seed)")
                med = " median"
            else:
                which, med = f"(`{b['name']}`)", ""
            bullets.append(
                f"- **Ranking transfers better than thresholds.** At the threshold tuned "
                f"on DADS, the highest{med} DroneAudioSet recall with at most 10% "
                f"false alarms{' on every seed' if med else ''} is {b['rec_cal']:.2f} at {pct(b['fa_cal'])} false alarms "
                f"{which}. Deployments must re-set the alarm threshold on local background "
                f"sound.")
        elif cal:
            bullets.append(
                "- **Ranking transfers better than thresholds.** At the threshold tuned on "
                "DADS no detector keeps its DroneAudioSet false alarms at or below 10%"
                f"{' on every seed' if multi else ''}. "
                "Deployments must re-set the alarm threshold on local background sound.")
    cnn = data["cnn"]
    if cnn and ok(cnn.get("das", math.nan)):
        rng = cnn.get("das_range")
        if len(data["seeds"]) > 1 and rng:
            swings = rng[1] - rng[0] > 0.2
            head = ("The upstream mel-CNN baseline swings with the training seed."
                    if swings else "The upstream mel-CNN baseline")
            text = (f"- **{head}** Median ROC-AUC {f3(cnn['indist'])} in-distribution and "
                    f"{cnn['das']:.3f} on DroneAudioSet, ranging {rng[0]:.3f}-{rng[1]:.3f} "
                    f"over {n_seeds(data)}.")
            rf, rc = cnn.get("rec_fixed_range"), cnn.get("rec_cal_range")
            if rf and rc:
                top = max(rf[1], rc[1])
                text += (f" Its median recall is {f2(cnn['rec_fixed'])} at 0.5 and "
                         f"{f2(cnn['rec_cal'])} at the DADS threshold (at most {top:.2f} on "
                         f"any seed)")
                text += (", so it catches almost no held-out drone clips."
                         if top < 0.2 else ".")
            bullets.append(text)
        else:
            bullets.append(
                f"- **The upstream mel-CNN baseline** scores ROC-AUC {f3(cnn['indist'])} "
                f"in-distribution and {cnn['das']:.3f} on DroneAudioSet (1 seed).")
    return "\n".join(bullets)


def render(data: dict) -> dict[str, str]:
    blocks = {"headline": headline(data), "results": table(data)}
    if data["fixture"]:
        blocks = {k: "**FIXTURE DATA - NOT A RESULT**\n\n" + v for k, v in blocks.items()}
    return blocks


def rewrite(text: str, blocks: dict[str, str]) -> str:
    for name in BLOCKS:
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        i, j = text.find(start), text.find(end)
        if i < 0 or j < i:
            raise SystemExit(f"README is missing the {start} ... {end} markers")
        text = text[: i + len(start)] + "\n" + blocks[name] + "\n" + text[j:]
    return text


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=pathlib.Path, default=REPO / "benchmarks" / "results")
    p.add_argument("--readme", type=pathlib.Path, default=REPO / "README.md")
    p.add_argument("--check", action="store_true",
                   help="do not write; exit 1 if the README differs from the generated blocks")
    a = p.parse_args()
    old = a.readme.read_text(encoding="utf-8")
    new = rewrite(old, render(collect(a.results)))
    if a.check:
        if new != old:
            print(f"{a.readme} is stale: run scripts/readme_tables.py", file=sys.stderr)
            return 1
        print(f"{a.readme} is up to date")
        return 0
    if new != old:
        a.readme.write_text(new, encoding="utf-8", newline="\n")
        print(f"rewrote {a.readme}")
    else:
        print(f"{a.readme} already up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
