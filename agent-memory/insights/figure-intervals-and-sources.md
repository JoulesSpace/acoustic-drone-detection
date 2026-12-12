---
title: Benchmark figures - which interval, which source
type: insight
date: 2026-12-11
tags: [plots, evaluation, uncertainty, gotcha]
---

# Benchmark figures: which interval, which source

- **Prefer the run's own CI.** drone-bench writes a schema v2 `ci` block per
  result (`unit`: `recording` for heldoutdas, `recording-group` for the DADS
  split, `clip` for older runs). `style.ci_or_bootstrap` reads that block first;
  before 2026-12-11 it ignored it and silently drew a clip-level bootstrap,
  which is too narrow because windows of one recording are correlated.
  `style.ci_desc` prints the unit and n into every footnote.
- **DET intervals resample recording groups.** Since 2026-12-11 every per-clip
  score is `{s, y, g}` (`g` = recording-group index in that evaluation set, in
  drone-bench and `heldoutdas` output), and `style.group_bootstrap` resamples
  whole groups within each class, like `rigor::bootstrap_cis_grouped`. Older
  result files without `g` fall back to a clip-level bootstrap, and the DET
  footnote then says the interval is too narrow.
- **Training seed beats the bootstrap CI on DroneAudioSet.** Over seeds 1-5 the
  per-recording CI misses most of the variance (`fusion` 0.855-0.946, mel-CNN
  0.34-1.00). Since 2026-12-12 `run_all_benchmarks.sh` writes
  `results/seeds/{heldoutdas,cnn}_s<N>.json` (`HELDOUT_SEEDS`), and
  `readme_tables.py` and `honest_gap` show the median with the seed range
  (`style.seed_runs` / `seed_spread`). `heldoutdas.json` / `cnn.json` stay a copy
  of the first seed for single-run readers (calibration, pareto, infographic).
- **`pareto.json` and `ratesweep.json` can lag behind.** Both were last run on an
  older clip-level split (commit dae11ac). `pareto.py` therefore takes the
  in-distribution AUC from the per-approach JSON (README split) and uses
  `pareto.json` only for latency and tier; `ratesweep.py` flags a clip-level
  split in its subtitle. Re-run both bins to remove the caveat.
- **Overlapping marks hide data.** In `honest_gap` the in-distribution ring is
  drawn large and on top, because `hps` scores the same in- and out of
  distribution and the filled dot used to cover it.
- Figures dropped as redundant (ROC, PR, roc_grid, metrics_bar, cost_quality,
  robustness_f1): reasons in `benchmarks/README.md`.
