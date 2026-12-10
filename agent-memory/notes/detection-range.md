---
title: Detection range - what the link-budget model says
type: note
date: 2026-12-10
tags: [range, link-budget, arrays, issue-1]
---

# Detection range - what the link-budget model says

Full write-up and numbers: `docs/detection-range.md`; code: `drone_range::link_budget` and the `range-study` bin
(writes `benchmarks/results/range_study.json`, schema `range-study/v1`). Answers GitHub issue #1.

- Model, not field result: only the detector curves Pd(SNR) are measured, and only on synthetic clips.
- Mavic-class drone, Pd >= 0.5, 1 s window, one MEMS mic: about 25-50 m quiet rural, 6-12 m suburban, 2-3 m urban.
- Ambient noise dominates: +10 dB ambient cuts range about 3x. A better mic barely helps.
- The detector is the largest lever: today's detectors sit about 10 dB below an ideal blade-pass harmonic
  detector, worth 3-6x in range.
- `10 log N` array gain is wrong for compact arrays in diffuse noise; compute it from the geometry (8 mics at
  15 cm gain far less than 9 dB). Arrays need metre-scale spacing to help much.
- Wind on a bare capsule ruins range; a furry windscreen is worth up to 14x in a breeze.
- Known issue: `drone-range/src/sim.rs` sets `ALPHA_REF_NP_PER_M` about 20x above ISO 9613-1 at 1 kHz, so
  `range-bench` results overstate absorption; fix pending.
- Validation needs a FIELD_PROTOCOL session at 5 / 15 / 30 / 60 / 100 m with ambient level, source level at 5 m
  and wind speed, scored with `fieldeval`.
