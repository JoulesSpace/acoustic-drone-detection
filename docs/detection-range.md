# How far away can a drone be heard? (detection range)

This page answers the questions "how long a distance can it detect?" and "what
extends the detection range?" with a transparent link-budget model,
`drone_range::link_budget`, and the `range-study` binary that sweeps it.

**Read this first: it is a model, not a field result.** The physics is standard
and the parameters come from cited sources, but the only *measured* inputs are
the detector curves `Pd(SNR)`, and those come from a white-noise SNR sweep on
synthetic clips. No distance-labelled field recordings have been scored yet
(see [Validation](#what-would-validate-it)). Treat the numbers as an
order-of-magnitude answer with an honest uncertainty band.

## Short answer

For a typical small consumer drone (DJI Mavic class, EU class C1 label
`L_WA` about 81 dB), detection probability at least 50 %, 1 s analysis window:

| setup | quiet rural (35 dB(A)) | suburban (48 dB(A)) | urban (60 dB(A)) |
|---|---|---|---|
| 1 cheap MEMS mic, today's detectors | **25-50 m** (7-150 m) | **6-12 m** (2-37 m) | **2-3 m** (up to ~10 m) |
| 8 MEMS mics, 15 cm spacing, today's detectors | 35-65 m (9-185 m) | 8-15 m (2-45 m) | 2-4 m (up to ~12 m) |
| 1 MEMS mic, near-ideal harmonic detector (bound) | ~160 m (45-455 m) | ~40 m (10-120 m) | ~10 m (2-30 m) |
| 16 MEMS mics, 15 cm, near-ideal detector (bound) | ~250 m (70-670 m) | ~60 m (16-180 m) | ~16 m (4-50 m) |

The first number of each pair uses a strict stand-alone alarm (about 5 %
false-positive rate). The second uses a tier-0 "cue" (about 20 % FPR, with a
camera or radar to confirm). The values in brackets span the source and
propagation uncertainty: from a quieter sub-250 g drone heard upwind to a
louder Phantom-class drone heard downwind.

Three things drive the answer far more than anything else:

1. **Background noise.** Each +10 dB of ambient noise cuts range by about 3x.
   The same drone that is detectable at 50 m in the countryside is detectable
   at a few metres next to a busy road.
2. **The detector algorithm.** Today's detectors (measured on synthetic data)
   are roughly 10 dB short of what an ideal blade-pass harmonic detector could
   do. Closing that gap is worth about 3-6x in range: the largest single lever.
3. **Wind on the microphone.** In a 3 m/s breeze a bare MEMS capsule is
   swamped by its own wind noise. A furry windscreen recovers about 14x.

Atmospheric absorption barely matters below about 300 m: changing between
hot-dry, cold-humid and cold-dry air moves the ranges by at most about 6 %. Spreading loss
(6 dB per doubling of distance) and noise set the limit.

## The model

Per 1/3-octave band from 100 Hz to 6.3 kHz (the 16 kHz pipeline's band):

```text
signal(r) = L_src(1 m) - 20 log10(r) - alpha_ISO9613(f, T, RH) * r - excess
noise     = ambient / G_diffuse(f)  (+)  (self-noise + wind) / N
SNR_weq   = S_total / (PSD_eq * 8 kHz)   with PSD_eq = sum_b S_b n_b / sum_b S_b
Pd(r)     = detector_curve( SNR_weq(r) + 5 log10(T / 1 s) [+ spectral-weighting gain] )
range     = farthest r with Pd >= 0.5
```

| term | value / law | source |
|---|---|---|
| source level | `L_WA` 75 / **81** / 88 dB (pessimistic / nominal / optimistic) | EU Reg. 2019/945 class labels: C1 limit 81 dB (since 2024); DJI Mavic 3 listed at 81-83 dB on the EASA register. 75 dB (sub-250 g, unlabelled) and 88 dB (Phantom / Inspire class) are stated assumptions |
| 1 m level | `L_pA(1 m) = L_WA - 11 dB` (free field, sphere) | definition of sound power |
| source spectrum | blade-pass harmonic stack peaking 160-500 Hz, then about -3 dB/oct to 2 kHz and -6 dB/oct above (`SOURCE_SHAPE_DB`) | assumption, qualitatively matching Kloet et al. 2017 and Zawodny et al. 2016 (NASA TM 20160010139) |
| spreading | 20 log10(r), -6 dB per doubling | Kloet et al. 2017 measured about 6 dB(A) per doubling for a hovering multirotor |
| absorption | full ISO 9613-1 relaxation model, 15 degC / 70 % RH default | ISO 9613-1:1993; unit-tested against the ISO 9613-2 Table 2 values |
| excess attenuation | +6 / 0 / -3 dB (ground effect, refraction, turbulence, rotor directivity) | uncertainty band, not a prediction; Kloet et al. 2017 saw up to 10 dB(A) directivity under a hovering multirotor |
| ambient | 35 / 48 / 60 dB(A) quiet rural / suburban / urban, EN 1793-3 traffic spectrum shape | typical daytime levels by land use: the ANSI/ASA S12.9 Part 3 annex categories are commonly cited as spanning roughly 40-66 dB(A) from very quiet suburban/rural to noisy urban, and quiet rural sites go lower. We could not check the standard's own table, so treat these as approximate and measure on site |
| MEMS self-noise | 33 dB(A) (INMP441: SNR 61 dB(A) at 94 dB SPL) | InvenSense INMP441 datasheet |
| measurement-mic self-noise | 18 dB(A) | typical low-noise condenser / class-1 capsule |
| wind noise | 65 dB(A) at 5 m/s on a bare capsule, `+40 log10(U)`, -6 dB/oct; foam -12 dB, fur -25 dB | engineering assumption after Strasberg 1988 (JASA 83(2)); **measure on site** |
| array gain | `N` against uncorrelated noise; `N^2 / sum_ij sinc(k d_ij)` against diffuse ambient | delay-and-sum theory, computed from the ULA geometry |
| detector curve | see below | measured (synthetic) and reference |

### Why "white-noise equivalent" SNR

`drone-bench --snr` measures each detector against white noise spread over
0-8 kHz. Real background noise is red: most of its power sits at low
frequencies, right on top of the drone's blade-pass harmonics. Comparing the
plain power ratio would be badly optimistic. So the model replaces the real
noise by the white noise whose density equals the real noise density *where
the drone's power is*, and looks the detector curve up at that SNR.

### Detector curves

| curve | what it is | Pd 0.5 reached at |
|---|---|---|
| `ref_strict` | reference, about 5 % FPR, ceiling 0.72 = assumed stand-alone recall ceiling on unseen drone models | about -5.5 dB |
| `ref_cueing` | reference, about 20 % FPR, ceiling 0.87 = assumed recall ceiling of a recall-first ensemble | about -11 dB |
| `ref_tonal_bound` | **bound**, not a detector we have: near-ideal blade-pass comb detector | about -22 dB |
| `<approach>@strict`, `<approach>@cue` | measured: TPR at FPR <= 5 % / 20 % from `benchmarks/results/snr_*/` | e.g. `hps` about -13 / -15 dB on synthetic clips |

On synthetic data the measured curves give ranges between the two reference
curves (single MEMS mic in quiet rural: 35-84 m depending on approach, best
`hps`). Synthetic positives are easier than real, unseen drones, so these are
optimistic. Re-running the sweep on DADS (or field data) and re-running
`range-study` updates every number automatically.

## Levers, ranked

Range factor relative to one bare MEMS mic and the strict detector, nominal
drone. The levers overlap, so do not multiply them blindly. The `combined`
row is computed jointly.

| lever | quiet rural | suburban | breezy rural (3 m/s) | why |
|---|---|---|---|---|
| better detector (toward the harmonic bound) | **x6** | **x6** | x6 | about 10 dB of algorithm headroom |
| furry windscreen | x1.0 | x1.0 | **x14** | only matters when wind dominates; then it is everything |
| optimal spectral weighting / band selection around harmonics | x1.5 | x1.9 | x9 | listen where the drone beats the noise (idealised bound) |
| quieter, shielded site (-6 dB ambient, lee side) | x1.9 | x2.0 | x4 | placement is cheap and strong |
| tiered cueing (accept 20 % FPR, confirm by camera / radar) | x1.9 | x1.9 | x1.9 | trades false alarms for range |
| 16 MEMS mics at 15 cm (2.25 m aperture) | x1.6 | x1.6 | x4 | gain against diffuse noise needs aperture |
| integration 1 s -> 10 s | x1.8 | x1.8 | x1.8 | +5 log10(T): slow, and the drone moves |
| boundary (ground-plate) mic | x1.4 | x1.4 | x2 | +6 dB signal, +3 dB diffuse noise |
| 8 MEMS mics at 15 cm | x1.2 | x1.2 | x2.8 | |
| 4 MEMS mics at 4.3 cm (`drone-doa` geometry) | x1.0 | x1.0 | x2 | 13 cm aperture: no gain against ambient below about 1 kHz |
| low-self-noise capsule | x1.0 | x1.0 | x1.0 | ambient, not the mic, is the floor at 35 dB(A) and above |
| combined: 8 mics + fur + 4 s + band selection + cueing | x9 (243 m) | x13 (80 m) | x210 (232 m) | |

Honest surprises worth stating:

- **"Array gain = 10 log10 N" is mostly a myth against ambient noise.** It only
  holds for noise that is uncorrelated between mics (self-noise, wind). Diffuse
  background noise is correlated across a compact array at the low frequencies
  where drones are loudest. The `drone-doa` 4-mic, 4.3 cm geometry gains almost
  nothing in calm conditions. Arrays still pay off: for direction finding, in
  wind, and when the aperture reaches metres. The `mems_ula8_ideal` tier shows
  what the textbook assumption would wrongly promise (x2.8).
- **A better microphone does not help in normal places.** A 33 dB(A) MEMS
  capsule is already below a 35 dB(A) countryside. Mic quality only matters at
  very quiet night-time sites.

## Comparison with the literature

| system | reported range |
|---|---|
| Ghouli et al. 2026, 8 INMP441 MEMS, 15 cm square, DJI Phantom | 50-60 m |
| Fraunhofer IDMT fielded sensor (vendor statement) | 50-200 m |
| Squarehead Discovair G2+, 128-mic array (vendor) | 90 / 120 / 180 m (Spark / Mavic Pro / S1000) |
| Kim et al. 2023, drone-to-drone with ego-noise | 20-60 m, accuracy 78 % -> 61 % |
| acoustic C-UAS class, best case (reviews) | 300-500 m |

Ghouli's measured 50-60 m for a Phantom with 8 MEMS mics falls inside the
model's 8-mic band for today's detectors (35-65 m nominal for a Mavic-class
drone in quiet surroundings, up to 100-185 m for a Phantom heard downwind). Very large arrays with mature detectors reaching 100-200 m
fit the near-ideal-detector rows with metre-scale apertures. Nothing in the
model supports kilometre ranges for small multirotors from a ground sensor.

## Reproduce

```bash
# 1. measured detector curves (synthetic; swap --synth for --data /work/data/dads)
MSYS_NO_PATHCONV=1 docker compose run --rm bench --synth --n 300 --out-dir /work/benchmarks/results/snr_clean
for s in 20 10 0 -5 -10 -15 -20 -25 -30; do
  MSYS_NO_PATHCONV=1 docker compose run --rm bench --synth --n 300 --snr=$s --out-dir /work/benchmarks/results/snr_$s
done
# 2. the study (prints the tables above, writes benchmarks/results/range_study.json)
MSYS_NO_PATHCONV=1 docker compose run --rm --entrypoint bash dev -c \
  "cargo run --release --manifest-path crates/drone-range/Cargo.toml --bin range-study"
```

Options: `--temp-c`, `--rh`, `--pd-target`, `--fpr-strict`, `--fpr-cue`,
`--approaches hps,sentry,...` (empty = all found), `--results-dir`, `--out`.

## JSON shape (`range-study/v1`)

`benchmarks/results/range_study.json` is one object. Every field a plot
needs:

```text
schema                "range-study/v1"
assumptions[]         plain-text model assumptions
params                { pd_target, fpr_strict, fpr_cue, atmosphere{temp_c, rel_humidity_pct, pressure_kpa},
                        r_min_m, r_max_m, integration_ref_s, band_budget_ref_range_m }
source_cases[]        { name: pessimistic|nominal|optimistic, lwa_db, excess_atten_db, note }
environments[]        { name, ambient_laeq_db, wind_mps, note }
hardware[]            { name, mics, spacing_m, self_noise_dba, windscreen_db, note }
detectors[]           { name, source: "reference-assumption"|"measured:<dir>", fpr, note,
                        points[]{ snr_db, pd } }                      -> Pd vs SNR plot
band_budget[]         { f_hz, a_weight_db, alpha_db_per_km, source_1m_db,
                        signal_at_ref_db, noise_by_env_db{<env>: dB} } -> spectrum / absorption plot
cells[]               { environment, hardware, detector, integration_s, band_select,
                        range_m{ pessimistic, nominal, optimistic }   (null = never reaches pd_target)
                        curve[]{ r_m, snr_db_nominal, pd_pessimistic, pd_nominal, pd_optimistic } }
                                                                      -> Pd vs distance with uncertainty band
levers[]              { environment, lever, description, delta_snr_db|null,
                        range_before_m, range_after_m, range_factor } -> lever bar chart
atmosphere_sensitivity[] { label, temp_c, rel_humidity_pct, environment, hardware, detector, range_nominal_m }
literature[]          { system, range_m, note }                       -> reference markers
```

Suggested figures: (1) Pd vs distance for `mems_single` and
`mems_ula8_15cm` in each environment with the pessimistic-optimistic band
shaded; (2) a heat map of `range_m.nominal` over environment x hardware for
one detector; (3) a lever bar chart per environment (`range_factor`, log
axis); (4) the band budget at 100 m (signal vs noise per environment).

## What is modelled vs measured

| part | status |
|---|---|
| spreading, ISO 9613-1 absorption, A-weighting, array coherence | standard physics, unit-tested |
| drone source level | regulatory label values (measured by manufacturers per EN ISO 3744), plus stated assumptions for the band ends |
| drone spectrum shape, ambient spectrum shape, wind-noise level | assumptions with cited motivation; the wind term is the least certain |
| excess attenuation | an uncertainty band, not modelled |
| detector `Pd(SNR)` | **measured**, but on synthetic clips against white noise; reference curves anchored to those plus unseen-drone recall |
| white-noise-equivalent SNR mapping | a modelling assumption (detector sees noise where the drone's power is) |
| range numbers | **not validated in the field** |

### What would validate it

A field session following [`FIELD_PROTOCOL.md`](../FIELD_PROTOCOL.md), plus
three extra measurements per session:

1. the ambient `L_Aeq` with any sound level meter (or a calibrated phone app),
   to place the session on the environment axis;
2. the drone's level at a known short distance (5 m), to pin `L_WA` and the
   spectrum shape for that airframe;
3. wind speed at mic height.

Scoring the 5 / 15 / 30 / 60 / 100 m recordings with `fieldeval` gives
measured Pd vs distance. Overlay those points on the predicted `cells[].curve`
for the measured ambient and source level. Agreement within the band
validates the model; a systematic offset calibrates the detector mapping. A
second session with a 4-8 mic array would test the array-gain claims, which
are the most counter-intuitive part.
