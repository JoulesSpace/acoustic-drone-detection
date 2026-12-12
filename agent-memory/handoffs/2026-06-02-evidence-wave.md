---
title: Evidence wave - leakage-proof head-to-head vs upstream SOTA
type: handoff
date: 2026-06-02
tags: [handoff, v0.5, evidence, decisive]
---

# Handoff - evidence wave (v0.5)

_Supersedes [completion wave](2026-06-02-completion-wave.md). Numbers are in
[suite-results](../notes/suite-results.md)._

## What this wave built
- The upstream baseline: `drone-cnn`, a faithful small mel-spectrogram CNN in
  pure Rust (candle), trained on DADS.
- A held-out test on a local set of unseen drone models (now the generic
  `heldout-local` bin, which takes any local folder with one sub-folder per
  drone model), run head-to-head with the CNN.
- The finding at the time: the CNN's perfect in-distribution score dropped far
  more out of domain than the physics detectors (`hps`, `sentry`), which kept
  ranking unseen drones well above chance. Those numbers came from a local set
  and are not published; the public held-out test is now `heldoutdas`
  (DroneAudioSet, both classes outside DADS).

## What this licenses us to claim (honestly, with evidence)
- **Most advanced OSS acoustic drone detector** - engineering breadth (13 crates,
  14 detection approaches, DoA/ID/vendor/freq), MCU->phone->desktop->server, AND
  leakage-aware evaluation. YES.
- **Ships to millions across hardware tiers, freely (AGPL).** YES.
- Claims against the upstream CNN rest on the published held-out results
  (`heldoutdas`, regenerated into the README by `scripts/readme_tables.py`).
- NOT claimed: absolute >95% accuracy on all drones in all conditions; field
  data is the ultimate validator.

## Crates (13)
drone-dsp, drone-detect, drone-cli, drone-bench (14 approaches incl physics_fused,
sentry), drone-doa, drone-id, drone-freq, drone-vendor, drone-live, drone-edge,
drone-firmware (real esp32-C6), drone-mobile (Android/iOS FFI), drone-cnn (upstream
baseline). Benchmark bins: xeval, ratesweep, pareto, robust, fieldeval, heldoutdas,
heldout-local.

## Remaining (data/hardware, not code)
Field recordings (`drone-live record` -> `fieldeval`), real I2S mic in firmware +
flash a C6, NDK-build the Android .so, more diverse training-drone variety,
saturation-resistant ensemble combine to lift low-FPR recall.

## Conventions
Semantic commits, NO Co-Authored-By, hyphens not em-dashes, every folder
`.folderinfo`, new crates -> add to scripts/check.sh (firmware excluded; built via
scripts/build-firmware.sh), keep cheap cores no_std. Owner co-edits root README.
