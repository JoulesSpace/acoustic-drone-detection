# Data sources

This project trains and benchmarks on **openly-licensed, third-party datasets**.
No proprietary data is redistributed here. Each dataset keeps its own upstream
license; respect those terms (several are research / non-commercial use only).

Stream a balanced subset of the primary dataset into `./data/` with:

```bash
docker compose run --rm data --per-class 300     # writes data/dads/ + labels.csv
```

## 1. Detection - DADS (primary)

- **What:** `geronimobasso/drone-audio-detection-samples` on HuggingFace.
  180,320 clips (163,591 drone / 16,729 no-drone), WAV, mono, 16 kHz, 16-bit,
  6.81 GB. Binary labels (`1` = drone, `0` = no-drone).
- **License:** MIT, no authentication required.
- **Used for:** the head-to-head detection benchmark (`drone-bench`). The class
  imbalance and size mean we stream and cap a balanced subset rather than
  downloading all 6.81 GB; see [`scripts/download_dads.py`](scripts/download_dads.py).
  The HF stream is ordered by label and source block, so the script draws one
  seeded pick per stratum across each class's whole index range (`--sampler
  spread`, default) and records sampler, seed and index histogram in
  `data/dads/sampling.json`. `--sampler head` (first N per class) reproduces
  pre-2026-12 subsets, which came from one or two source blocks only.
  The subset can be filtered against a local exclusion reference folder
  (`scripts/exclude_dads.py`, or `DADS_EXCLUDE_REFERENCE` in
  `scripts/run_all_benchmarks.sh`); matching clips are marked `excluded=1`,
  skipped by every loader, and each result records the excluded count.
- **Link:** https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples

## 2. Hard negatives / confounders

- **ESC-50** - 2000 environmental clips, 50 classes (CC BY-NC).
  https://github.com/karolpiczak/ESC-50 - the canonical "unknown" source, and a
  supply of hard negatives (engines, machinery) for the robustness suite.
- **UrbanSound8K** - urban sound classes (engine idling, jackhammer) used as
  hard rotary/harmonic negatives against the drone hum.

## 3. Held-out test - DroneAudioSet

- **What:** `ahlab-drone-project/DroneAudioSet` (HuggingFace, MIT, 42.6 GB,
  parquet shards, 16 kHz, 1- and 8-channel mics). Indoor recordings with two
  real drones for drone-based search and rescue; mics sit tens of cm from the
  drone. Configs: `drone-only`, `drone-with-source` (drone plus a played-back
  sound), `source-only` (played-back sounds or room silence, no drone).
- **Not in the DADS merge**, so it is held out on both classes.
- **Used for:** `heldoutdas` (and `robust --das`): `drone-only` and
  `drone-with-source` are positives, `source-only` negatives.
- **Download:** never whole. `scripts/download_droneaudioset.py` fetches an
  evenly spaced set of shards one at a time (default 6 + 4 + 10 shards, about
  2 GB transferred), keeps up to ten 1 s windows per recording from the first
  mic channel (about 40 MB on disk) and deletes each shard after use:

  ```bash
  docker compose run --rm --entrypoint python data scripts/download_droneaudioset.py
  ```

## 4. Heavier / specialized (optional, later work)

- **DREGON** (Inria, 8-channel, 44.1 kHz) - localization / ego-noise; manual zip
  links, academic use.

## Notes on honest evaluation

- **Resample to a common 16 kHz** rate (sources mix 16 k / 44.1 k / variable).
- **Commercial-safe licenses:** only DADS and DroneAudioSet (MIT) are clearly
  commercial-friendly; ESC-50 / UrbanSound8K / DREGON are non-commercial or
  academic-use.
- **Avoid leakage:** split by recording / drone / environment, not by random
  clip shuffle. A random clip-level split on DADS leaks shared source
  recordings across train and test and inflates results; see
  [`agent-memory/notes/honest-limitations.md`](agent-memory/notes/honest-limitations.md)
  and the cross-dataset / hard-negative evaluations.
