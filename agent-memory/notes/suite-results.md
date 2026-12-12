---
title: Suite results - all task heads (v0.2)
type: note
date: 2026-06-01
tags: [benchmark, results, doa, id, freq, robustness]
---

# Suite results - all task heads

Companion to [benchmark-results](benchmark-results.md) (detection detail). All
numbers are reproducible via the commands in the README / `benchmarks/README.md`.

## Detection (12 approaches, real DADS 300+300, 50/50)
Best `feature_fusion` F1 1.000 / ROC-AUC 1.000; `mfcc_lr` & `fusion` F1 0.997.
8 of 12 meet/beat published CNN baselines (≈0.93-0.955 F1). All 90-2400×
real-time on desktop. Calibrated `F1*` shows even `template` is a strong ranker
(0.706→0.986). Full table in the README and `benchmark-results.md`.

## Direction of arrival - `drone-doa` (simulated, 4-mic ULA @0.043 m, 120 Hz src)
| SNR | MAE | RMSE (±80°) | RMSE within ±60° |
|-----|-----|-----|-----|
| 20 dB | 1.22° | 2.25° | **0.88°** |
| 10 dB | 2.82° | 4.10° | 2.60° |
| 0 dB | 9.02° | 11.60° | 10.70° |
GCC-PHAT with **coherence-gated** PHAT whitening (classic PHAT flattened the
peak for a narrowband drone - key fix). `no_std` core. Endfire (±70/80°) carries
most of the error (steep sin θ mapping). Simulated, not real multi-mic - the
honest caveat.

**Reality check vs field literature.** Published real-world acoustic DoA lands
at **6-42°**, not sub-degree: Ghouli (8-mic MEMS square, 15 cm) gets MAE 6.3° /
2D position ~1.2 m at 50-60 m; Toma (19-mic Zylia, 4.5 cm, on/near a UAV) gets
DoA RMSE ~42°. So our 0.88° is a clean-simulation best case; a real array with a
small aperture and outdoor noise should be expected in the single-digit-to-tens
of degrees. Effective acoustic range is typically **50-200 m** for a single
array. See [[prior-art]] for the calibration band and citations.

## Type ID - `drone-id`
Linear softmax on pooled MFCC mean/std over class folders
(`<dir>/<class>/*.wav`); an MLP head would likely do better. Synth 4-class =
1.000. No real-data result is published here yet.

## Blade-pass frequency - `drone-freq`
Synth (known f0 80-250 Hz): MAE ~1 Hz (0.88 @20 dB, 1.98 @0 dB), **0% octave
error** at all SNRs. Real DADS drones: median f0 ≈ **231 Hz** (IQR 227-234),
secondary cluster ~120 Hz. RPM = f0/blades (context only; f0 is what's measured).

## Robustness - `drone-bench --snr` sweep (clean/20/10/0/−10 dB)
Learned/cepstral methods (mfcc_lr, mfcc_mlp, gtcc_lr, spectral_gate, cepstrum,
envelope_periodicity) hold ROC-AUC **>0.95 down to −10 dB**. Naive baselines
collapse (`band_ratio` 0.30, `template` 0.43 at −10 dB) - quantifies why the
feature/learned methods are worth it. Curves: `benchmarks/plots/robustness_*.png`.

## Cross-dataset - `xeval` (local option)
`xeval` trains on DADS and tests on a local folder of drone recordings
(`--positives <dir>`) against ESC-50 hard negatives (or `--negatives <dir>`).
No recordings ship with the repo, so there is no public `xeval` result. ESC-50
is IN the DADS merge ([[dads-is-a-merge-superset]]), so its numbers are upper
bounds; the public held-out test is `heldoutdas` below.

## ⭐⭐ Held-out tests: `heldoutdas` (public, main) and `heldout-local` (generic)
The main held-out test is **`heldoutdas`**: DroneAudioSet, both classes outside
DADS. It is near-field and indoors with few airframes, so it does not replace a
test on many different drone models; for that, **`heldout-local`** takes any
local recordings of unseen drone models (one sub-folder per model) with ESC-50
negatives (inside DADS, so recall per model is the clean metric there). Current
`heldoutdas` numbers live in the README, generated from the result JSON by
`scripts/readme_tables.py`; do not copy them here by hand.

An earlier run on a local set of unseen drone models (not published) showed:
ranking transfers far better than DADS-tuned thresholds; `hps` was the most
robust single detector, `physics_fused` did not lead there;
the **`sentry`** recall-first ensemble (soft-OR of hps + envelope +
feature_fusion + mfcc_lr, calibrated on a DADS slice) raised recall at 0.5 at the
cost of more false alarms (soft-OR saturation hurts its very-low-FPR points).

## ⭐⭐⭐ Head-to-head vs the upstream SOTA CNN (`drone-cnn`)
We implemented a faithful published-style **mel-spectrogram CNN** (candle, the
published drone-audio CNN family). It scores ~0.99-1.00 in-distribution on DADS
and is very unstable on DroneAudioSet across training seeds (ROC-AUC 0.34-1.00
over seeds 1-5, median about 0.55), with near-zero recall at both thresholds on
every seed. `drone-cnn --das` runs the `heldoutdas` protocol so the comparison
sits next to our detectors (`scripts/readme_tables.py`). Caveat: small faithful
net, not max-capacity.

Training seed matters for every learned detector: on DroneAudioSet `fusion`
and `feature_fusion` move by about 0.09 ROC-AUC between seeds, more than their
per-recording bootstrap CI, so held-out numbers are reported over seeds.
Calibration matters hugely: several detectors rank well but are badly placed at
threshold 0.5 or the DADS-tuned threshold; `template`/`band_ratio` fire on
almost everything. Field data and better invariances (not more DADS) are the
path forward.

### Augmentation (`robust`)
`robust` retrains `mfcc_lr`/`feature_fusion`/`gtcc_lr`/`mfcc_mlp` on DADS
augmented with noise/SNR/gain/time-shift + ESC-50 hard-negative mix-in and
scores plain vs augmented on DroneAudioSet (or on local folders with
`--positives`). Its numbers come from the next benchmark run; do not copy them
here by hand.

### Hard-negative false-positive rate (ESC-50 classes, threshold 0.5)
- `fusion`: 2% overall FPR (most robust); slight chainsaw bleed.
- `hps`: **chainsaw 0.82** (strong harmonic stack fools the comb).
- `envelope_periodicity`: engine 0.32, helicopter 0.32 (shared rotor AM).
- `feature_fusion`: rain 0.32 (broadband).
- Wind / sea / fire / dog / clapping ~never trigger.
→ Real confounders are **other rotary/harmonic machines** (chainsaw, engine,
helicopter), exactly as the literature warns.

## Sample-rate & bit-depth limits - `ratesweep`
- **Sample rate:** detection is essentially **flat from 8 kHz upward** for strong
  detectors (mfcc_lr, feature_fusion, spectral_gate ~0.99-1.0). `hps`/`band_ratio`
  wobble (harmonic resolution suffers as the fixed-1024 frame coarsens at higher
  rates; 8 kHz also discards >4 kHz content). A cheap 8 kHz mic costs almost
  nothing for the strong detectors.
- **Bit depth:** remarkably robust - ROC-AUC holds **down to 4-bit**. Only `hps`
  PR-AUC degrades at 6/4-bit (quantization muddies the harmonic peaks it
  multiplies). Edge ADCs are fine.
- Caveat: DADS is 16 kHz native, so >8 kHz points are informational; frame fixed
  at 1024.

## Distance estimation - `drone-range` (the hardest property head)
Physics range simulator (1/r spreading + frequency-dependent air absorption
`alpha~f^2` + ambient floor so SNR falls with range), 10-200 m, 30% loudness
jitter as confounder. Regression **MAE 12.6 m** (median 10.5 m); 20 m-bin
accuracy 59% overall (100% at 0-20 m, noise-limited at far range). **Key
ablation: level-only MAE 27.1 m -> +tilt 16.0 m -> full 12.6 m** - the
air-absorption spectral tilt (level-invariant, unit-tested) carries range info
beyond loudness, the range-specific cue. no_std core. Simulator-only (no ground
reflection/wind/drone-type loudness); real band ~61-98% (Kim drone-to-drone
61-78% @ 20-60 m, Kang ground-array 94-98% @ 5-50 m). Distance is the hardest
head; needs UaVirBASE/Svanstrom/DREGON real data to move past simulation.

## Blind source separation - `drone-bss` (multi-UAV / ego-noise layer)
FastICA (from-scratch Jacobi eigensolver + tanh fixed-point) on simulated
instantaneous mixtures: **mean SIR improvement 56 dB**, **100% drone recovery**.
Payoff is detection-rescue on MASKED scenes: `hps` recall **17% -> 100%**
(drone+noise), `spectral_gate` **0% -> 92%**; ~no lift when sources are
equal-loudness (honest - BSS only helps when a source is buried). Caveats:
instantaneous mixing only (real is convolutive -> freq-domain ICA/IVA is next),
M>=K, synthetic. This is the "multiple drones / heavy noise" robustness layer
Kang's review names.

## Caveats (carry into review)
- DADS subset numbers are in-distribution; no recording-level grouping (DADS
  exposes none) → possible leakage. DoA & some synth numbers are simulation.
- `drone-id` real numbers are on a class-balanced subset (unknown is 16× larger).
- Next: group-aware splits, larger subsets, real multi-mic for DoA, MLP/CNN
  heads for ID, distance/SNR regression (DroneAudioSet has labels).
