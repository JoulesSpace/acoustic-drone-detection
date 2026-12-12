# Benchmarks

Apples-to-apples evaluation of the acoustic drone-detection suite. Each detection
approach (see `crates/drone-bench/src/approaches/`) turns a clip into a confidence
in `[0, 1]`; the harness scores them, computes metrics, and emits JSON that the
Python/matplotlib plotters render. Other task heads (DoA, type-ID, frequency) have
their own crates and benchmarks.

## Run it (docker-first)

```bash
# fetch a real dataset subset into ./data/dads
docker compose run --rm data --per-class 300

# benchmark all 12 detectors on real data (add --kfold 5, --snr 0, --threshold ...)
docker compose run --rm bench --data /work/data/dads
docker compose run --rm plot                     # → plots/*.png + *.svg (every figure below)
```

## Figures (`docker compose run --rm plot`)

`plot.py` renders every figure whose input JSON exists in `results/` and skips
the rest with a message, so a partial result set still renders. Each figure is
written as PNG (README) and SVG (print).

| figure | input | what it shows |
|---|---|---|
| `det` | per-approach `<approach>.json` (`scores`) | detection error tradeoff: miss rate vs false-alarm rate, both log; marks 1% and 5% false alarms; key gives misses with a recording-group bootstrap interval and ROC-AUC with the run's recording-grouped CI |
| `calibration` | `<approach>.json` (`scores`, `brier`) + `heldoutdas.json` | reliability diagrams with bin shares and ECE on the DADS test split; Brier score in-distribution vs DroneAudioSet against the constant-0.5 line |
| `honest_gap` | `xeval.json`, `seeds/heldoutdas_s<N>.json` and `seeds/cnn_s<N>.json` (else `heldoutdas.json`, `cnn.json`) (+ `heldout_local.json` if present) | **the core message**: per approach, in-distribution vs cross-dataset vs held-out DroneAudioSet ROC-AUC (dumbbell), plus DroneAudioSet recall next to its false-alarm rate; DroneAudioSet marks are the median over training seeds with the seed range as their line; a local `heldout-local` run adds a diamond mark |
| `pareto` | `pareto.json` (+ `<approach>.json`, `heldoutdas.json`) | latency vs ROC-AUC with the frontier; in-distribution AUC from the per-approach results when present (same split as the README); second panel on held-out DroneAudioSet |
| `robustness_roc` | `snr_<level>/` dirs | ROC-AUC vs SNR, one 95% band on the best detector at the noisiest level |
| `ratesweep` | `ratesweep.json` | ROC-AUC vs sample rate and bit depth |

ROC, precision-recall, ROC small multiples, `metrics_bar`, `cost_quality` and
`robustness_f1` are no longer rendered: on this split every ROC curve hugs the
corner (the DET spreads the same curves out), the classes are balanced so PR adds
nothing over ROC, the bar chart repeated the README table without the held-out
column, and cost vs oracle-threshold F1 duplicated `pareto` and `robustness_roc`.

Options: `--results DIR --out DIR --theme light|dark|both --stamp TEXT`
(dark variants get a `_dark` suffix). Confidence intervals: the drone-bench
schema v2 `ci` block is preferred (it resamples whole recordings or recording
groups, and its unit is printed in every footnote); a `<metric>_ci: [lo, hi]`
(or `{lo, hi}`, or `<metric>_lo`/`_hi`) field also works, and for ROC-AUC a
bootstrap over the per-clip `scores` is the last resort. Each score is
`{s, y, g}`: confidence, label and the index of the clip's recording group in
that evaluation set (drone-bench and `heldoutdas` write it). The DET band and
miss-rate intervals, and that fallback, resample whole groups within each class
(`style.group_bootstrap`, fixed seed, tested by `test_style_bootstrap.py`);
result files without `g` fall back to clips and the footnote says the interval
is too narrow. Without any CI, figures show point estimates.

The signal-chain poster uses the same style:
`docker compose run --rm --entrypoint python plot scripts/infographic.py [--theme both]`.

### Visual language (`style.py`)

One module owns colour, type, sizes and export for every figure. Each approach
has a **fixed colour in every figure** (8-hue validated categorical palette,
light and dark steps; CVD-checked adjacent pairs): `hps` blue, `sentry` orange,
`fusion` aqua, `feature_fusion` yellow, `envelope_periodicity` magenta,
`physics_fused` green, `mfcc_lr` violet, upstream `mel-CNN` red. Baselines and
template matchers are neutral grey (with a fixed dash pattern when one must
stand out). Series are direct-labelled, so identity never rests on colour alone.

### Previewing without real results

`fixtures/` holds hand-made **fixture** JSON in the real schema for
`ratesweep` (numbers transcribed from `agent-memory/notes/suite-results.md`),
`heldoutdas` and `cnn` (invented placeholders); every CI is a placeholder.
Figures built from it are stamped "FIXTURE DATA - NOT A RESULT". Render into a
scratch dir outside the repo, never into `plots/`:

```bash
docker run --rm --network none -v "$PWD:/work" -v "<scratch>:/out" drone-plot:dev \
  --results /work/benchmarks/fixtures --out /out
```

`scripts/bench.sh [args]` does bench+plot in one go (defaults to synthetic).

### Full refresh (every bin, reproducible)

```bash
# data (all gitignored under ./data; mount a shared folder over /work/data if you keep one)
docker compose run --rm data --per-class 1000                       # data/dads (balanced DADS)
docker compose run --rm --entrypoint python data \
  scripts/download_droneaudioset.py --drone-shards 6 --mixed-shards 4 --source-shards 10
# plus a checkout of ESC-50 -> data/esc50 (see DATA_SOURCES.md)

# run everything; pass the commit so run_meta records it inside the container
# (add -e LOCAL_MODELS=/work/data/local-models to also run heldout-local,
#  -e XEVAL_POSITIVES=<dir> [-e XEVAL_NEGATIVES=<dir>] to also run xeval, and
#  -e HELDOUT_SEEDS="1 2 3" to change the training seeds of heldoutdas / drone-cnn)
MSYS_NO_PATHCONV=1 docker compose run --rm -e DRONE_BENCH_GIT_COMMIT=$(git rev-parse HEAD) \
  --entrypoint bash dev scripts/run_all_benchmarks.sh

# then figures and the README result blocks
docker compose run --rm plot --theme both
python3 scripts/readme_tables.py
```

### README result blocks (`scripts/readme_tables.py`)

The result bullets and the detection table in the top-level `README.md` are
generated, never hand-typed. `scripts/readme_tables.py` (stdlib only) reads
`results/*.json` and rewrites the text between `<!-- headline:start -->` /
`<!-- headline:end -->` and `<!-- results:start -->` / `<!-- results:end -->`.
The held-out column is `heldoutdas` (plus `drone-cnn` for the mel-CNN row),
aggregated over training seeds: rows rank by the median DroneAudioSet ROC-AUC,
the bracket is the range over seeds, and recall and false-alarm rate are medians.
With one seed file it falls back to the bootstrap CI and says "1 seed". Recall
is always printed with its false-alarm rate at the same threshold (0.5 and the
DADS-calibrated one). A
`heldout_local.json` or a local `xeval.json`, if present, adds a generically
labelled column. Fixture
input is stamped "FIXTURE DATA - NOT A RESULT". `--check` exits 1 when the
README is stale; `--results DIR` reads another results folder.

## Held-out tests

- **`heldoutdas` is the main held-out test.** DroneAudioSet
  (`ahlab-drone-project`, HF, MIT) is outside the DADS merge on both classes,
  so its ROC-AUC is not inflated by leakage on either side. It is near-field
  (mics tens of cm from the drone) and indoors with few airframes, so it does
  not replace a test on many different drone models.
- **Protocol: several training seeds.** The seed sets the DADS fit /
  calibration split (for the mel-CNN also weight init and batch order), and it
  moves DroneAudioSet
  ROC-AUC far more than the per-recording bootstrap CI shows (up to 0.09 for
  `fusion` and 0.34-1.00 for the mel-CNN over seeds 1-5). So
  `run_all_benchmarks.sh` runs `heldoutdas` and `drone-cnn` once per seed in
  `HELDOUT_SEEDS` (default `1 2 3 4 5`) into `results/seeds/heldoutdas_s<N>.json`
  and `results/seeds/cnn_s<N>.json`, and copies the first seed to
  `heldoutdas.json` / `cnn.json` for the figures that read a single run
  (`calibration`, `pareto`, the infographic). The README table and `honest_gap`
  report the median and the range over seeds.
- **`heldout-local` covers many drone models with your own recordings.** It
  takes `--positives <dir>` with one sub-folder per drone model
  (`<dir>/<model>/*.wav`, any sample rate, cut into 1 s windows) and pairs them
  with ESC-50 negatives. There is no default path and nothing is downloaded;
  results are only as held out as the recordings you supply (they must not be
  in DADS). The negatives are inside DADS, so its ROC-AUC is indicative and
  recall per drone model is the headline. `drone-cnn --models-dir <dir>` and
  `drone-vendor --data <dir>` read the same layout.
- **`xeval` is a local cross-dataset test.** `--positives <dir>` takes any
  folder of drone recordings not in DADS (WAVs, searched recursively, 1 s
  windows); the negatives are ESC-50 confusable classes or a local folder
  (`--negatives <dir>`, one sub-folder per class for the false-positive table).
  Without `--positives` it prints a note and exits without a result.

## Benchmark binaries (`crates/drone-bench/src/bin/`)

Run any via the dev container, e.g.
`docker compose run --rm --entrypoint bash dev -c "cargo run -r --manifest-path crates/drone-bench/Cargo.toml --bin <name> -- --data /work/data/dads"`:

| bin | what it answers | plot |
|---|---|---|
| `drone-bench` (main) | per-approach metrics on one split | det / calibration (and the in-distribution marks elsewhere) |
| `xeval` | **local cross-dataset** (train DADS → test `--positives <dir>` + ESC-50 or `--negatives <dir>`) + per-confounder false-positive rate | honest_gap.png (only if run) |
| `pareto` | **speed↔accuracy frontier** + hardware-tier assignment | pareto.png |
| `ratesweep` | accuracy vs **sample rate** {8k-44.1k} and **bit depth** {4-16} | ratesweep.png |
| `robust` | does training-time **augmentation** narrow the cross-dataset gap, scored on DroneAudioSet (`--das`) or local folders (`--positives`) | - (JSON) |
| `heldoutdas` | **the main held-out test, both classes outside DADS**: DADS-trained detectors on DroneAudioSet (drone-only / drone-with-source vs source-only) | honest_gap.png, pareto.png |
| `heldout-local` | recall per drone model on **local recordings** (`--positives <dir>`, one sub-folder per model; ESC-50 negatives are in DADS) | honest_gap.png (only if run) |
| `fieldeval` | DADS-trained detectors on owner-recorded field clips | - (JSON) |
| `range-study` (in `crates/drone-range`) | **detection range**: Pd vs distance per environment / hardware tier / detector, plus range levers; reads the `snr_*/` sweep below | - (JSON `range_study.json`, schema in [`docs/detection-range.md`](../docs/detection-range.md)) |

Robustness SNR sweep: `bench --snr <dB> --out-dir results/snr_<dB>` for several
levels (plus `snr_clean`), then `docker compose run --rm plot` → robustness_{roc,f1}.png.

## Result JSON: schema v2 additions (all additive)

Every result file keeps its earlier fields unchanged. Schema v2 only **adds**
fields, so older readers keep working; readers can detect v2 via
`run_meta.schema_version == 2`.

### `run_meta` (every file)

Top-level object in every report (`xeval.json`, `heldoutdas.json`,
`heldout_local.json`, `robust.json`, `ratesweep.json`, `fieldeval.json`, `cnn.json`) and in
every per-approach `<approach>.json` of the main bin. `pareto.json` is a
top-level JSON array, so to stay compatible each **row** carries its own copy.

| field | meaning |
|---|---|
| `schema_version` | version of these additions (2) |
| `bin`, `crate_version` | producing binary and `drone-bench` version |
| `git_commit`, `git_dirty` | source commit (`DRONE_BENCH_GIT_COMMIT` env wins, else `git rev-parse HEAD`, else `"unknown"`); dirty flag or `null` |
| `date_utc` | ISO 8601 UTC run time |
| `rustc_version` | `rustc --version` of the compiler that built the binary |
| `seed` | data split / generation seed |
| `args` | full command line |
| `datasets[]` | `{name, role, path, n_clips, n_pos, n_neg, subset, sampling}` for every dataset read; `role` is `train`, `calibration`, `test`, `train+test`, ...; `subset` says how it was drawn; `sampling` is the dataset folder's `sampling.json` (DADS: sampler, seed, per-class stream index range, span and 20-bin histogram) or `null`; `coverage` is `{ok, min_span, classes: [{class, span, occupied_bins, bins}]}` checked from it, or `null`; `exclusion` is `{rows_before, rows_after, reference_matches}` from the folder's `labels.csv`, or `null` |
| `dads_excluded_reference_matches` | DADS clips skipped because they match the local exclusion reference (0 if none marked, `null` if no DADS was read) |
| `dads_rows_before_exclusion`, `dads_rows_after_exclusion` | DADS manifest rows before / after excluded rows are dropped |

**Recording groups (leakage control).** `data/dads/labels.csv` carries a third
`group` column (blocks of 500 adjacent DADS source numbers, merged with the
ESC-50 `src_file` or `--reference` recording of any clip whose audio matches a
local reference file; method in `sampling.json` `grouping`). Every split is
group-disjoint: `Dataset::group_split` (single split and the DADS calibration
slice) and `Dataset::group_folds` (stratified group k-fold), and the `fusion` /
`sentry` stacking holdouts bucket by group. In-distribution CIs resample groups
(`unit: "recording-group"`); xeval / robust cross-dataset CIs resample source
files and ESC-50 `src_file`s. xeval, robust, heldoutdas, heldout-local and
fieldeval drop DADS training clips whose decoded audio equals a test clip, or
whose manifest group names a recording the test set uses (DADS clips matched to
a local cross-dataset recording by md5 carry that recording as their group), plus
the rest of their group, and log the counts (`train_duplicates_of_test`,
`train_dropped_for_overlap` in `xeval.json`; `fit_duplicates_of_test`,
`fit_dropped_for_overlap` in `heldoutdas.json`). Results from before this change
used clip-level splits and are not comparable.

**Exclusion reference.** The DADS subset can be filtered against a local
exclusion reference folder (`scripts/exclude_dads.py`: md5 of file bytes and of
decoded samples); matching rows get `excluded=1` in `labels.csv`, every loader
(drone-bench bins, drone-cnn, `embeddings/`) skips them, and `run_meta` records
the count.

**Coverage guard.** The DADS HF stream is ordered by label and source block,
so a subset taken from the head of each class trains on one source. Every bin
that reads DADS checks `sampling.json` first and prints a loud warning when it
is missing or a class spans less than 80% of its rows (or fills less than 80%
of the histogram slices). Set `DRONE_BENCH_STRICT_COVERAGE=1` to make that an
error. The sampler itself is covered by `python3 -m unittest
scripts/test_download_dads.py` (stdlib only, run in CI; not in
`scripts/check.sh` because the dev image has no python3).

### Confidence intervals (`MetricCis` objects)

Percentile bootstrap, class-stratified (positive / negative counts fixed per
resample), 1000 resamples by default (`--n-boot`, `--boot-seed`; `--n-boot 0`
turns it off and omits the fields).

```json
{"level": 0.95, "n_boot": 1000, "seed": 20261210, "unit": "clip", "n_units": 1000,
 "threshold": 0.5, "roc_auc": {"lo": 0.97, "hi": 0.99},
 "recall": {"lo": 0.90, "hi": 0.95}, "f1": {"lo": 0.91, "hi": 0.95}}
```

`recall` and `f1` are at `threshold`. `unit` is `"clip"` or a cluster name:
`heldoutdas` and the `robust` DroneAudioSet section resample whole
`"recording"`s, `heldout-local` whole `"source-file"`s, because windows cut from one
recording are correlated and a clip bootstrap would understate the width. An
undefined metric (e.g. AUC with one class) gives `null` bounds.

| file | new CI fields |
|---|---|
| `<approach>.json` (main bin) | `ci` |
| `xeval.json` | per approach `cross_ci`, `indist_ci` |
| `heldout_local.json` | per approach `ci` (threshold 0.5), `ci_calibrated` (DADS-calibrated threshold; its `recall` is the CI of `recall_unseen_calibrated`); per model `per_model[]` |
| `heldoutdas.json` | per approach `ci`, `ci_calibrated` (new file, see below) |
| `robust.json` | per condition `cross_ci`; with `--das` also `das_roc_auc`, `das_ci`, and per detector `das_auc_lift`; `held_out.note` is now a generated string |
| `ratesweep.json` | per row `ci` |
| `pareto.json` | per row `ci` (recall / F1 at 0.5; note the row's `f1` is the best-threshold F1) |
| `fieldeval.json` | per approach `field_ci` |

### `heldoutdas.json` (new)

Top level: `description`, `framing`, `fixed_threshold`, `train_frac`,
`n_dads_fit`, `n_dads_calib`, `n_test`, `n_test_pos`, `n_test_neg`,
`n_test_recordings`, `test_configs` (windows per subset), `positives_held_out`,
`negatives_held_out` (both `true`), `approaches[]` sorted by ROC-AUC, `run_meta`.
Per approach: `roc_auc`, `roc_auc_drone_only`, `roc_auc_drone_with_source`,
`pr_auc`, `recall_fixed`, `precision_fixed`, `f1_fixed`, `fpr_fixed`,
`dads_calibrated_threshold`, `dads_calib_f1`, `recall_calibrated`,
`precision_calibrated`, `f1_calibrated`, `fpr_calibrated`, `f1_oracle_best`
(threshold picked on the test scores; optimistic), `brier`, `ci`,
`ci_calibrated`, `per_config[]` and `per_factor{factor: [...]}` with
`{value, label, n, rate_calibrated, rate_fixed, mean_score}` (rate = fraction
called drone: recall for label 1, false-positive rate for label 0),
`mean_infer_ms`.

## ⚠ Read this before quoting numbers

In-distribution DADS numbers are **leakage-inflated** (DADS is a *merge superset*
of short clips; a random split puts near-duplicates in train+test). The honest
signal is **held out**: the main number is `heldoutdas` on DroneAudioSet, both
classes outside DADS (see "Held-out tests"); `xeval` and `heldout-local` add
local cross-dataset checks on your own recordings. Full honesty
writeup: [`agent-memory/notes/honest-limitations.md`](../agent-memory/notes/honest-limitations.md)
and [`suite-results.md`](../agent-memory/notes/suite-results.md).

## Hardware tiers

`pareto` assigns each detector to a tier; see
[`MODEL_CARDS.md`](MODEL_CARDS.md):
- **tiny-edge** (esp32-class MCU): `band_ratio`, `hps`, `spectral_gate` - and the
  `drone-edge` crate cross-compiles the rule detector to riscv32imc (~17-27 KB).
- **balanced** (phone / Pi): `mfcc_lr`, `gtcc_lr`, `mfcc_mlp`, `cepstrum`,
  `envelope_periodicity`, `template`, `spectrogram_template`.
- **max-accuracy** (server): `feature_fusion`, `fusion`.

## The 12 detection approaches

| name | idea | tier |
|---|---|---|
| `band_ratio` | baseline: mean band-energy ratio | tiny-edge |
| `hps` | harmonic product spectrum / comb | tiny-edge |
| `spectral_gate` | flatness/entropy/band-ratio + logistic | tiny-edge |
| `template` | cosine to averaged drone spectrum | balanced |
| `spectrogram_template` | 2D spectro-temporal template | balanced |
| `cepstrum` | cepstral / autocorrelation periodicity | balanced |
| `envelope_periodicity` | amplitude-modulation spectrum | balanced |
| `mfcc_lr` | MFCC + logistic regression | balanced |
| `gtcc_lr` | gammatone cepstral coeffs + logistic | balanced |
| `mfcc_mlp` | MFCC + small MLP | balanced |
| `feature_fusion` | fused MFCC+spectral+harmonic+cepstral + logistic | max-accuracy |
| `fusion` | logistic stack (ensemble) over the classics | max-accuracy |

> **Synthetic data lies:** `--synth` is trivially separable (~1.0 for everyone) -
> it validates plumbing only. Real spread shows on DADS, and real *generalization*
> only shows cross-dataset (`xeval`).
