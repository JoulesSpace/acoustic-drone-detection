# Acoustic Drone Detection

[![CI](https://github.com/JoulesSpace/acoustic-drone-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/JoulesSpace/acoustic-drone-detection/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Rust 2021](https://img.shields.io/badge/rust-2021-orange.svg)](https://www.rust-lang.org/)
[![no_std core](https://img.shields.io/badge/core-no__std-green.svg)](crates/drone-dsp)
[![edge: esp32 / riscv32](https://img.shields.io/badge/edge-esp32%20%2F%20riscv32-8a2be2.svg)](crates/drone-edge)

**A Rust DSP and machine-learning toolbox for detecting drones from sound.** A
shared `no_std` signal-processing backbone feeds many task heads - detection,
direction-of-arrival, type and vendor ID, blade-pass / RPM, range, and source
separation - each benchmarked head-to-head on real data and ready to lower onto
esp32-class edge hardware. Built with an emphasis on **honest evaluation**:
recording-grouped, cross-dataset, and held-out tests over the optimistic
in-distribution numbers most of the field reports.

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/signal_chain_dark.svg"><img src="assets/signal_chain.svg" alt="Acoustic drone detection - signal chain, physics and the honest number" width="100%"></picture>

<sub>The full signal chain with this project's real parameters: rotor acoustics, pressure wave, propagation, sampling, ADC quantization, STFT blade-pass comb, hardware tiers, and the honest held-out test. Regenerate with `docker compose run --rm --entrypoint python plot scripts/infographic.py --theme both`.</sub>

## Try it in your browser

**[joulesspace.github.io/acoustic-drone-detection](https://joulesspace.github.io/acoustic-drone-detection/)**: open the page, allow the microphone (or play one of the synthetic example clips) and watch the detector work live. You see a scrolling spectrogram with the estimated blade-pass fundamental and its harmonic comb, a smoothed confidence meter, an alarm with hysteresis, and the blade-pass frequency and rotor RPM. It is the training-free `drone-edge` detector compiled to WebAssembly (`crates/drone-wasm`), the same code that runs on the esp32 firmware. All processing stays in the browser; nothing is uploaded. Expect false alarms from other steady harmonic sounds such as fans and engines.

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/web-demo-dark.png"><img src="assets/web-demo-light.png" alt="Web demo: spectrogram of a synthetic drone with the blade-pass comb overlaid, next to the detector in alarm at confidence 0.98 with the blade-pass frequency and rotor speed read out" width="100%"></picture>

Run it locally (Docker only, nothing installed on the host): `bash scripts/build-web.sh --serve`, then open <http://localhost:8080>. Design notes: [`web/DESIGN.md`](web/DESIGN.md).

**Notable mention** worth checking out: [batear-io/batear](https://github.com/batear-io/batear) for simple drone detection on esp32-S3+mic.

## Results at a glance

<picture><source media="(prefers-color-scheme: dark)" srcset="benchmarks/plots/honest_gap_dark.svg"><img src="benchmarks/plots/honest_gap.svg" alt="In-distribution vs cross-dataset vs held-out DroneAudioSet ROC-AUC per approach, plus recall and false alarms on DroneAudioSet" width="100%"></picture>

<!-- headline:start -->
- **In-distribution scores flatter.** On a split of the training dataset (DADS, with no recording shared between fit and test) the 14 detectors score ROC-AUC 0.84-1.00. Training and test still come from one collection, so these numbers are optimistic and are not what a deployment sees.
- **The held-out test is DroneAudioSet.** With both classes outside DADS (600 drone + 600 drone-free one-second windows from 120 recordings) the best median ranker is `mfcc_lr` at ROC-AUC 0.962 (0.959-0.977 over 5 training seeds). DroneAudioSet is near-field and indoors with few airframes, so it does not replace a test on many different drone models.
- **Training seed moves the held-out results.** Over 5 training seeds, 7 of 14 detectors move their DroneAudioSet ROC-AUC by more than 0.02, up to 0.09 (`fusion`: 0.855-0.946). The per-recording bootstrap CI does not include this, so rankings closer than the seed range are not resolved.
- **Ranking transfers better than thresholds.** At the threshold tuned on DADS, the highest median DroneAudioSet recall with at most 10% false alarms on every seed is 0.28 at 0% false alarms (`physics_fused`, median over seeds; recall 0.26-0.33, false alarms at most 0% on every seed). Deployments must re-set the alarm threshold on local background sound.
- **The upstream mel-CNN baseline swings with the training seed.** Median ROC-AUC 0.998 in-distribution and 0.554 on DroneAudioSet, ranging 0.339-1.000 over 5 training seeds. Its median recall is 0.01 at 0.5 and 0.00 at the DADS threshold (at most 0.11 on any seed), so it catches almost no held-out drone clips.
<!-- headline:end -->
- **How far away?** About 25-50 m for a Mavic-class drone with one cheap MEMS mic in quiet countryside, a few metres next to traffic: see [docs/detection-range.md](docs/detection-range.md).

In-distribution intervals are 95% bootstrap CIs that resample whole source recordings. DroneAudioSet numbers are the median over several training seeds, with the range over seeds in brackets, because the training seed moves them more than that bootstrap CI shows. The result bullets above and the benchmark table below are generated by `scripts/readme_tables.py` from the result JSON written by the benchmark bins (`scripts/run_all_benchmarks.sh`), which also records git commit, date, dataset subset and seed. A test on many different drone models needs local recordings: `heldout-local` takes any folder with one sub-folder per drone model (see [`benchmarks/README.md`](benchmarks/README.md)).

## TOC

1. [Scope](#1-scope)
2. [On Audio and Sound](#2-on-audio-and-sound-human-reasoning) (human reasoning)
3. [Problem Layers](#3-problem-layers-human-reasoning) (human reasoning)
4. [Possible Approaches](#4-possible-approaches-human-reasoning) (human reasoning)
5. [Constraints of v0.1.0](#5-constraints-of-this-projects-first-iteration-v010) (human reasoning)
6. [Implementation](#6-implementation)
7. [Contributing](#7-contributing)
8. [License](#8-license)

## 1. Scope

Design an acoustic drone detection pipeline, and validate the ideas in
simulation. The questions this project answers:

- Detection. What makes a drone signature distinguishable from background sound? What features or representations would you feed a model, and how would you know it's actually working?
- Direction of Arrival. If you used multiple microphones, how would you estimate where the drone is? What does array geometry buy you, and what are the trade-offs?
- Robustness. Real deployments are noisy - literally. Wind, rain, overlapping sources, varying drone types. How would you stress-test your approach? This is where simulation earns its keep: you control what you throw at it.
- System Design. What would a real deployment look like? How many microphones, in what configuration, at what sample rate? What detection range would you expect and why? What are the fundamental physical limits? (Detection range: see [`docs/detection-range.md`](docs/detection-range.md).)

## 2. On Audio and Sound (Human reasoning)

**Sound** is the pressure of a material (mostly air) fluctuating over time. Sound travels at `355 m/s` in air at 40 degrees Celsius and `343 m/s` in air at 20 degrees Celsius, so environmental conditions are relevant to detection.

**Microphones** come in different types, based on the physical quantity that changes with pressure:
  + magnetic (dynamic) microphones measure the vibration of air as it moves the microphone head up and down; they are omnidirectional
  + laser microphones measure the vibration (pressure) of an object the laser points at, interferometrically; they are unidirectional
  + other types exist: the gyroscopes in phones can sample audio at a low rate, and smart materials like piezo crystals turn pressure on a surface into electrical impulses

**Sample frequency** is how many times per second a microphone measures this pressure at one point.
  + old phones like a Nokia sampled around 8k measurements per second
  + a common rate today is `44.1 kHz`, which most microphones and hardware support
  + higher rates exist for studio or specialised equipment

**Audio** is how the sound is stored by digital devices:
  + an ADC (Analog-Digital-Converter) converts electrical pulses from a microphone to a binary signal / value
  + the resolution of this conversion depends on the ADC: older ones gave `8 bit`, newer ones `24 bit`, `32 bit`, or better
  + audio is usually stored compressed, since a raw `.wav` file (a pickled array of samples) takes a lot of storage
  + audio compression is lossy: humans do not need the whole spectrum to, for example, recognize a voice. Many codecs exist (e.g. those implemented in the `ffmpeg` project); modern ones include `.mp3`, `.m4a`, and `.opus` (used by WhatsApp). These differences matter for data quality: a lossy codec can erase the cues needed to predict finer properties of a drone or the situation.

## 3. Problem Layers (Human reasoning)

Acoustic drone detection is not one algorithm; it is a stack of engineering
problems, each constraining the ones around it. **Detection, localization,
tracking, and type-ID are not separate layers** - they are different *outputs*
of one inference layer asked of the same signal.

1. **Requirements & metrics** - defines what "good" means: required outputs,
   detection range, environments, threat model, and the error-cost asymmetry. A
   missed drone usually costs more than a false alarm, so detection leans toward
   recall - but the operational metric is *false-alarms-per-hour at a required
   recall*, not raw false-positive rate (drones are rare, so base rate makes a
   flat FPR misleading).
2. **Sensors** - mic technology (MEMS, condenser, piezoelectric, fiber-optic),
   count, geometry, directionality, frequency/dynamic range, weatherproofing.
   Sets what is physically observable.
3. **Signal acquisition (front-end)** - what the hardware already did to the
   signal before you see it: ADC characteristics, automatic gain control,
   on-device denoise, beamforming, codec, sample rate / bit depth. Commercial
   mics and phones alter the signal in ways that can erase drone cues.
4. **Compute** - where inference runs (MCU, edge node, server, cloud), with its
   latency, power, and memory budgets. Directly limits algorithm complexity.
5. **Data** - datasets and their diversity (drones, distances, weather,
   terrain), labeling, augmentation, synthetic data, and field/continual
   collection. Usually the dominant uncertainty; cross-environment
   generalization is the hard part.
6. **Signal processing / representation** - denoise, framing/windowing, and the
   representation itself: FFT/STFT, mel, MFCC, cepstral, harmonic features.
   Blind source separation (ICA/IVA) lives here when several drones or strong
   interferers must be separated.
7. **Inference** - one chain, several outputs: detection, type, direction-of-
   arrival, tracking, RPM / distance / health. The design choice is which
   outputs are realistically achievable from the available signal.
8. **System architecture** - beyond a single node: multi-node ("swarm")
   cooperation and synchronization, plus cross-modal fusion (RF, radar, EO/IR,
   lidar). Acoustic often serves as the cheap, non-line-of-sight gate that
   *cues* heavier sensors.
9. **Validation & robustness** - performance vs SNR, weather, unseen drones, and
   hard negatives; the dominant failure modes; and honest cross-dataset
   evaluation.
10. **Deployment & operations** - power, enclosure, networking/outages,
    monitoring, and lifecycle (drift detection, field-data pipeline,
    retraining), plus security (evasion, spoofing, jamming, decoys) and
    cost/scalability per node.

This repo currently lives mostly in layers 6-9 (signal processing through
validation), with `drone-edge` / `drone-live` reaching into 3-4 (acquisition
and edge compute). Real sensor front-ends and full deployment/operations are the
open ends.

## 4. Possible Approaches (Human reasoning)

There is no single "drone-detection algorithm". We benchmark several methods
against the same data and compare accuracy, robustness, compute, and
deployability - the goal is the *simplest approach that stays reliable under
realistic conditions*, not the most complex model.

- **Detection from frequency structure** - propellers produce harmonic peaks.
  `audio -> FFT/STFT -> representation -> detector`. Detectors range from band
  energy, harmonic-product-spectrum, cepstrum, and spectrogram templates to
  MFCC + classifier (logistic / random forest / SVM), CNNs on spectrograms, and
  audio foundation models (e.g. YAMNet). Open question: do cheap DSP methods
  suffice before reaching for ML? (`drone-bench` benchmarks 12 such approaches.)
- **Detection from periodicity** - rotor rotation makes drone audio strongly
  periodic, so autocorrelation, cepstrum, amplitude-modulation, and blade-pass
  estimation can detect even when individual frequency peaks are buried in
  noise. (`drone-freq`, `envelope_periodicity`.)
- **Drone attribute estimation** - beyond yes/no: `type`, `rotor_count`, `rpm`,
  `direction`, `elevation_angle`, `distance`, `speed`, `motor_health`,
  `rotor_damage`. Some are correlated and estimable jointly; distance-range
  classification is shown feasible in the literature. (`drone-id`, `drone-freq`.)
- **Direction of arrival & localization** - multiple synchronized mics enable
  TDOA (GCC-PHAT), beamforming, and super-resolution (MUSIC / ESPRIT) plus
  triangulation. Questions: mic count, spacing (`d < c / 2*f_max` to avoid
  spatial aliasing), achievable angular accuracy, and degradation with noise.
  (`drone-doa`, simulated; real-world DoA is ~6-42 deg, not sub-degree.)
- **Robustness** - wind, rain, traffic, construction, aircraft, birds, multiple
  drones, unseen models. `drone + background + synthetic noise = test scenario`,
  scored as a function of SNR. The real confusers are other rotary/harmonic
  machines (chainsaw, engine, helicopter). (`drone-bench --snr`, `xeval`, plus a
  hard-negative suite.) Software noise-cancellation can help where the noise is
  periodic or white (subtract the predictable part, "rausrechnen"); and it is
  worth talking to people who detect unique events in noisy real-time data (e.g.
  [hydrop-systems](https://hydrop-systems.com/), [kinemic](https://kinemic.com/de/)).
- **Sensor design** - single mic (cheap, detection only) vs array (direction,
  beamforming, better SNR) vs directional / fiber-optic / laser mics (higher
  SNR, smaller search space). Mixed setups are future work.
- **Hardware exploration** - ESP32-S3 / -P4, Arduino / AVR8-class, embedded
  Linux, Jetson, and FPGA (we have one, ~45k LUTs). Map the accuracy / latency /
  power / cost tradeoff, and the field enclosure (weatherproofing, and depending
  on the threat, EMP/laser hardening). (`drone-edge` is a `no_std` cross-build
  proof.)
- **Data strategy** - public sets (DADS, DroneAudioSet, Kaggle, HuggingFace;
  e.g. the [Drone Sound Detection set](https://share.google/rMNhLehvEraoAqpfG)),
  self-recorded flights, and augmentation (added noise, SNR levels, codec
  degradation, sample-rate reduction, reverberation). The key uncertainty is how
  well a model trained on one dataset transfers to entirely different
  environments and drones.
- **Multi-sensor fusion** - acoustic + RF + radar + EO/IR + thermal. Acoustic is
  the low-power, non-line-of-sight modality that cues the others (fielded by
  Fraunhofer IDMT; RF-assisted variants by Toma et al.).
- **Validation** - the same metrics for every approach: precision, recall, F1,
  ROC-AUC, PR-AUC, false-alarm rate (detection); angular and position error
  (localization); latency, power, memory, range (deployment).

## 5. Constraints of this projects first iteration (v0.1.0)

- Only one real drone available for testing.
- Limited hardware: esp32-S3, -C6, and -P4 modules, plus a few Arduino boards (notably the 4 GB-RAM one).
- Hardly any specialised microphones on hand (one camera mic, otherwise phone and laptop mics).
- Limited AI budget of 50 EUR (the Claude weekly limit).
- Limited dev time: a single afternoon for v0.1.0.

## 6. Implementation

Built in Rust for fast, typed iteration on real DSP - and so the core can later
be lowered onto edge hardware (esp32 xtensa / riscv). It is structured as a
multi-task suite: one shared DSP backbone, a common evaluation harness, and many
task heads. Crates live under `crates/` (no workspace yet, by design):

| crate | what it does |
|---|---|
| `drone-dsp` | `no_std` DSP backbone: Hann window, real FFT (`microfft`), spectral features; math via `libm` |
| `drone-detect` | `no_std` heuristic detector (energy in band + dominant tone), the transparent baseline |
| `drone-bench` | evaluation harness: `Approach` trait, datasets, metrics with bootstrap CIs, 14 detection approaches, and the analysis bins `xeval`, `heldoutdas`, `heldout-local`, `pareto`, `ratesweep`, `robust`, `fieldeval` |
| `drone-doa` | direction of arrival: GCC-PHAT TDOA + ULA geometry (`no_std` core) |
| `drone-id`, `drone-vendor` | drone type and vendor recognition |
| `drone-freq` | blade-pass frequency / RPM estimation |
| `drone-range` | distance estimation and the detection-range link budget (`range-study`) |
| `drone-bss` | blind source separation (FastICA) for several drones or ego-noise |
| `drone-synth` | deterministic synthetic drone and hard-negative audio (fans, pumps, engines, wind) propagated to mic arrays with Doppler, ISO 9613-1 absorption and ground reflection, with exact JSON labels; for augmentation and stress tests, not a substitute for real recordings (`crates/drone-synth/README.md`) |
| `drone-cnn` | upstream mel-CNN baseline in pure Rust (candle), optional CUDA |
| `drone-edge`, `drone-firmware` | training-free `no_std` detector and real esp32-C6 firmware |
| `drone-live`, `drone-mobile` | live microphone (cpal) and a C ABI / JNI layer for Android / iOS |
| `drone-wasm` | `wasm-bindgen` wrapper over `drone-edge` for the [in-browser demo](web/): resampling, framing, alarm hysteresis, blade-pass estimate |
| `embeddings/` | experimental: frozen pretrained audio encoders + logistic head, GPU docker service `embed` |

### Capabilities at a glance

| task | crate | headline result | notes |
|---|---|---|---|
| **Detection on held-out data** | `drone-bench` | DroneAudioSet, both classes outside DADS: see the generated table below | near-field and indoors; `heldout-local` for local recordings of many drone models |
| **Detection range** | `drone-range` | **25-50 m** rural, 6-12 m suburban (1 MEMS mic, model) | [docs/detection-range.md](docs/detection-range.md); not yet field-validated |
| **Direction of arrival** | `drone-doa` | **RMSE 0.88°** @20 dB (±60°), 2.8° @10 dB | 4-mic ULA, simulated (v0.1.0 run) |
| **Type ID** | `drone-id` | multiclass from class folders (`<dir>/<class>/*.wav`) or a synthetic set | linear softmax; no published real-data result yet |
| **Blade-pass freq / RPM** | `drone-freq` | synth **f0 MAE ~1 Hz, 0% octave error** | real DADS drones cluster ~230 Hz (v0.1.0 run) |
| **Robustness to noise** | `drone-bench --snr` | learned methods hold ROC-AUC > 0.95 down to **-10 dB** SNR | in-distribution; see the robustness figure |

### Detection benchmark

Every approach emits a confidence in `[0,1]`, so all are comparable on the same
splits. *In-dist* = DADS held-out split (grouped by recording, same collection, so optimistic); *DroneAudioSet* =
both classes held out (`heldoutdas`), the main held-out test, reported as the
median and range over training seeds. A local
cross-dataset run (`xeval` on your own drone recordings) adds a column when its
result exists.
Recall is always given together with its false-alarm rate at the same threshold
(0.5, and the threshold calibrated on DADS), because recall alone flatters a
detector that fires on everything.

<!-- results:start -->
| approach | in-dist AUC | DroneAudioSet AUC median [range over seeds] | DroneAudioSet recall @ false alarms (0.5), median | DroneAudioSet recall @ false alarms (DADS threshold), median | ms / clip |
|---|---|---|---|---|---|
| `mfcc_lr` | 0.996 | 0.962 [0.959-0.977] | 0.28 @ 0% | 0.21 @ 0% | 0.85 |
| `mfcc_mlp` | 0.996 | 0.957 [0.954-0.961] | 0.31 @ 0% | 0.21 @ 0% | 0.84 |
| `physics_fused` | 0.999 | 0.945 [0.936-0.964] | 0.37 @ 0% | 0.28 @ 0% | 104.84 |
| `template` | 0.981 | 0.945 [0.944-0.946] | 1.00 @ 60% | 0.01 @ 0% | 0.74 |
| `gtcc_lr` | 0.996 | 0.937 [0.930-0.965] | 0.28 @ 0% | 0.17 @ 0% | 1.40 |
| `feature_fusion` | 0.997 | 0.921 [0.850-0.938] | 0.18 @ 0% | 0.04 @ 0% | 2.69 |
| `sentry` | 0.998 | 0.921 [0.920-0.957] | 0.93 @ 25% | 0.80 @ 8% | 67.48 |
| `hps` | 0.915 | 0.917 [0.916-0.917] | 0.92 @ 22% | 0.92 @ 21% | 0.91 |
| `fusion` | 0.997 | 0.878 [0.855-0.946] | 0.25 @ 0% | 0.28 @ 0% | 38.53 |
| `spectrogram_template` | 0.955 | 0.792 [0.762-0.806] | 0.48 @ 21% | 0.31 @ 12% | 0.83 |
| `envelope_periodicity` | 0.972 | 0.715 [0.715-0.715] | 0.25 @ 2% | 0.41 @ 10% | 63.25 |
| `cepstrum` | 0.947 | 0.712 [0.712-0.712] | 0.51 @ 16% | 0.62 @ 21% | 35.02 |
| `band_ratio` | 0.841 | 0.601 [0.601-0.601] | 0.64 @ 52% | 0.33 @ 24% | 0.82 |
| `spectral_gate` | 0.996 | 0.569 [0.531-0.617] | 0.04 @ 0% | 0.04 @ 0% | 1.32 |
| mel-CNN (upstream baseline) | 0.998 | 0.554 [0.339-1.000] | 0.01 @ 0% | 0.00 @ 0% | - |

<sub>Generated by `scripts/readme_tables.py` from benchmarks/results. DroneAudioSet columns: 5 training seeds (1-5) of heldoutdas and drone-cnn, run at commits `04951f7` (seed 1) and `fb3a51a` (seeds 2-5). The AUC is the median over seeds and the bracket is its range (min-max) over training seeds, not a confidence interval; recall and false-alarm rate are medians over seeds, taken separately. Rows are ranked by the median AUC. In-distribution AUC and ms / clip come from one drone-bench run (mel-CNN: median over its seeds). DroneAudioSet is near-field and indoors with few airframes, so it does not replace a test on many different drone models.</sub>
<!-- results:end -->

Caveats: DroneAudioSet is near-field and indoors with few airframes, so it does
not replace a test on many different drone models; run `heldout-local` on your
own recordings for that. Details and the full methodology are in
[`benchmarks/README.md`](benchmarks/README.md) and
[`agent-memory/notes/honest-limitations.md`](agent-memory/notes/honest-limitations.md).

### Benchmark figures

All figures follow the reader's light or dark theme on GitHub and use one colour
per approach throughout. Regenerate them with `docker compose run --rm plot --theme both`.

<table>
<tr>
<td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="benchmarks/plots/det_dark.svg"><img src="benchmarks/plots/det.svg" alt="DET curves: miss rate vs false-alarm rate, top four detectors with ROC-AUC" width="100%"></picture><br><sub><b>DET</b> &middot; drones missed vs false alarms, both log, with ROC-AUC per detector; in-distribution split</sub></td>
<td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="benchmarks/plots/calibration_dark.svg"><img src="benchmarks/plots/calibration.svg" alt="Reliability diagrams on the DADS test split and Brier score in-distribution vs DroneAudioSet" width="100%"></picture><br><sub><b>Calibration</b> &middot; are the scores probabilities? Reliability in-distribution, Brier score held out</sub></td>
</tr>
<tr>
<td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="benchmarks/plots/robustness_roc_dark.svg"><img src="benchmarks/plots/robustness_roc.svg" alt="ROC-AUC vs SNR" width="100%"></picture><br><sub><b>Robustness</b> &middot; ROC-AUC as white noise is added to the test clips</sub></td>
<td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="benchmarks/plots/ratesweep_dark.svg"><img src="benchmarks/plots/ratesweep.svg" alt="Sample-rate and bit-depth sweep" width="100%"></picture><br><sub><b>Cheap microphones</b> &middot; accuracy vs sample rate and ADC bit depth</sub></td>
</tr>
<tr>
<td colspan="2"><picture><source media="(prefers-color-scheme: dark)" srcset="benchmarks/plots/pareto_dark.svg"><img src="benchmarks/plots/pareto.svg" alt="Latency vs ROC-AUC with hardware tiers, in-distribution and on DroneAudioSet" width="100%"></picture><br><sub><b>Speed vs accuracy</b> &middot; in-distribution and on held-out DroneAudioSet, with hardware tiers</sub></td>
</tr>
</table>

Every interval in these figures says what it is in its footnote (95% CI and the
resampled unit: recordings for DroneAudioSet, recording groups for the DADS
split). ROC, precision-recall, a metric bar chart and cost vs F1 are no longer
rendered: they repeated the DET curves, the table above or the speed vs accuracy
figure without adding information.

### Quick start (Docker-first)

```bash
# Generate a synthetic drone signal and analyze it (writes into ./data)
docker compose run --rm detector synth   --out /data/test.wav --fundamental 120
docker compose run --rm detector analyze --input /data/test.wav

# Fetch the datasets and run every benchmark (in-dist, k-fold, heldoutdas, robust,
# SNR sweep, ratesweep, pareto; xeval / heldout-local only with local folders),
# then render all figures and the README tables
scripts/run_all_benchmarks.sh
docker compose run --rm plot --theme both
python3 scripts/readme_tables.py

# How far away can a drone be heard? (writes benchmarks/results/range_study.json)
docker compose run --rm --entrypoint bash dev -c \
  "cargo run -r --manifest-path crates/drone-range/Cargo.toml --bin range-study"

# Other task heads (run inside the dev toolchain container)
docker compose run --rm --entrypoint bash dev -c \
  "cargo run -r --manifest-path crates/drone-doa/Cargo.toml --bin doa-bench"   # direction of arrival
docker compose run --rm --entrypoint bash dev -c \
  "cargo run -r --manifest-path crates/drone-id/Cargo.toml -- --synth"          # drone-type ID

# Full check suite: folderinfo lint, fmt, clippy -D warnings, tests, no_std + wasm builds
docker compose run --rm dev

# In-browser demo: build the wasm + page into web/dist, smoke-test, serve on :8080
bash scripts/build-web.sh --serve
```

> On Git Bash (Windows) prefix docker commands with `MSYS_NO_PATHCONV=1`, or use
> PowerShell - otherwise `/data/...` args get rewritten. See `CLAUDE.md`.

Agent working memory - decisions, insights, domain notes, and session handoffs -
is tracked in [`agent-memory/`](agent-memory/MEMORY.md).

## 7. Contributing

Contributions are welcome. The workflow is:

```
fork -> branch [name]/feat|fix-[short-name] -> PR -> address feedback -> merge
```

Everything builds and tests in Docker (no host Rust toolchain needed); run the
full correctness oracle with `docker compose run --rm dev` before opening a PR.
See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, conventions (no em-dashes,
`no_std`-clean core, a `.folderinfo` per directory), and how the check suite
runs in CI.

## 8. License

This project is licensed under the **GNU Affero General Public License v3.0**
(AGPL-3.0-or-later) - strong copyleft with a network-use clause, so anyone who
runs a modified version, including over a network, must share their source.

```
Acoustic Drone Detection
Copyright (C) 2026 Julia Yukovich

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU Affero General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version. See the LICENSE file for the full text.
```

Datasets retain their original upstream licenses and are not redistributed here;
see [DATA_SOURCES.md](DATA_SOURCES.md). If you use this work, citation metadata
is in [CITATION.cff](CITATION.cff).
