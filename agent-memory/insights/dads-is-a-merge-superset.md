---
title: DADS is a merge superset - pick held-out sets carefully
type: insight
date: 2026-06-01
tags: [datasets, evaluation, leakage, gotcha]
---

# DADS is a merge superset - cross-dataset tests must avoid its members

The DADS dataset (`geronimobasso/drone-audio-detection-samples`) we benchmark on
is a **merge/superset of other datasets**, not a primary recording set:
- **Positives** merge several public drone sets: SPCup19 Egonoise, DREGON,
  DroneNoise DB, AUDROK, drone-fault (Yi 2023), and others.
- **Negatives** merge: UrbanSound8K, TUT Acoustic Scenes 2017, ESC-50, DNC.

**Consequence for evaluation:** training on DADS and "testing" on one of its
member sets (e.g. ESC-50) is **NOT held-out** - those samples are (partly) already in DADS. Such a
"cross-dataset" result is optimistic (overlap leakage on top of the within-DADS
recording-level leakage).

**A truly disjoint cross-dataset test must use a source NOT in the merge:**
- **DroneAudioset** (`ahlab-drone-project`, MIT, multi-mic, low-SNR) - both
  classes; this is what `heldoutdas` uses.
- Local recordings of unseen drone models (`heldout-local`, one sub-folder per
  model) - positives + type/brand.
- **RWDA** (IEEE-DataPort, multi-ch) - positives + DoA.
- For negatives genuinely outside DADS: AudioSet aircraft/helicopter subsets, or
  freshly recorded confounders.

`xeval` is now a generic local option (`--positives <dir>`): its test positives
must come from recordings outside the merge, and its ESC-50 negatives are inside
it, so its numbers are **upper bounds**, not held-out. Its hard-negative
*confusion* analysis (which ESC-50 confounders fool which detectors) stays
useful. The public held-out test is `heldoutdas` (DroneAudioSet).

See [[honest-limitations]] and [prior-art](../reference/prior-art.md).
