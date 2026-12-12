#!/usr/bin/env bash
# Run the full detection benchmark refresh in one go, inside the dev container:
#   in-distribution (single split + 5-fold), SNR sweep, heldoutdas (the main
#   held-out test) and the drone-cnn baseline over several training seeds,
#   robust (scored on DroneAudioSet), ratesweep and pareto. Local extras run
#   only when their folder is set: heldout-local (LOCAL_MODELS) and xeval (XEVAL_POSITIVES, optionally
#   XEVAL_NEGATIVES). Every result JSON carries bootstrap CIs and run_meta.
#
# Data layout expected under $DATA (default: data):
#   dads/            scripts/download_dads.py --per-class 1000
#   droneaudioset/   scripts/download_droneaudioset.py
#   esc50/           karolpiczak/ESC-50 checkout
#
# Training seeds for the held-out test:
#   HELDOUT_SEEDS="1 2 3 4 5" (default) runs heldoutdas and drone-cnn once per
#   seed into $OUT/seeds/heldoutdas_s<N>.json and $OUT/seeds/cnn_s<N>.json;
#   scripts/readme_tables.py and the honest_gap figure report the median and
#   the range over them. The first seed is also copied to $OUT/heldoutdas.json
#   and $OUT/cnn.json for the figures that read a single run. Every other bin
#   uses SEED (default 1).
#
# Optional local extras (nothing is downloaded for them):
#   LOCAL_MODELS=<dir>     local drone recordings not in DADS, one sub-folder per
#                          drone model (<dir>/<model>/*.wav): adds heldout-local
#   XEVAL_POSITIVES=<dir>  local drone recordings not in DADS (any WAVs under
#                          <dir>): adds the xeval cross-dataset run
#   XEVAL_NEGATIVES=<dir>  local non-drone recordings for xeval (default ESC-50)
#   DADS_EXCLUDE_REFERENCE=<dir>
#                          local exclusion reference folder: DADS clips matching
#                          any audio file in it are marked excluded=1 in
#                          dads/labels.csv (scripts/exclude_dads.py) and skipped
#                          by every loader; run_meta records the count. Needs
#                          python3; without it, run that script first (e.g. in
#                          the data image) and this only checks it was applied.
#
# Usage (from the repo root; pass the commit so run_meta can record it, since a
# git worktree's .git file does not resolve inside the container):
#   MSYS_NO_PATHCONV=1 docker compose run --rm \
#     -e DRONE_BENCH_GIT_COMMIT=$(git rev-parse HEAD) \
#     --entrypoint bash dev scripts/run_all_benchmarks.sh
set -euo pipefail

DATA="${DATA:-data}"
OUT="${OUT:-benchmarks/results}"
SEED="${SEED:-1}"
HELDOUT_SEEDS="${HELDOUT_SEEDS:-1 2 3 4 5}"
read -r -a HELDOUT_SEED_LIST <<< "$HELDOUT_SEEDS"
FIRST_SEED="${HELDOUT_SEED_LIST[0]}"
MANIFEST="crates/drone-bench/Cargo.toml"

cargo build --release --manifest-path "$MANIFEST" --bins
BIN="${CARGO_TARGET_DIR:-crates/drone-bench/target}/release"
mkdir -p "$OUT" "$OUT/seeds"

if [ -n "${DADS_EXCLUDE_REFERENCE:-}" ]; then
  echo "== DADS: exclusion against a local reference folder =="
  if command -v python3 >/dev/null 2>&1; then
    python3 scripts/exclude_dads.py --data "$DATA/dads" --reference "$DADS_EXCLUDE_REFERENCE"
  elif grep -q '"exclusion"' "$DATA/dads/sampling.json" 2>/dev/null; then
    echo "no python3 here; $DATA/dads/sampling.json already records an exclusion, using it"
  else
    echo "ERROR: DADS_EXCLUDE_REFERENCE is set but python3 is missing and $DATA/dads has" \
         "no exclusion recorded; run scripts/exclude_dads.py first" >&2
    exit 2
  fi
fi

echo "== in-distribution (DADS, 50/50 split) =="
"$BIN/drone-bench" --data "$DATA/dads" --seed "$SEED" --out-dir "$OUT"

echo "== in-distribution (DADS, 5-fold CV) =="
"$BIN/drone-bench" --data "$DATA/dads" --seed "$SEED" --kfold 5 --out-dir "$OUT/kfold5"

echo "== SNR sweep (white noise on the test clips) =="
"$BIN/drone-bench" --data "$DATA/dads" --seed "$SEED" --out-dir "$OUT/snr_clean"
for db in 20 10 0 -10; do
  # `--snr=` form: clap would read a bare negative value as a flag.
  "$BIN/drone-bench" --data "$DATA/dads" --seed "$SEED" --snr="$db" --out-dir "$OUT/snr_$db"
done

for s in "${HELDOUT_SEED_LIST[@]}"; do
  echo "== heldoutdas (DroneAudioSet, both classes held out), seed $s =="
  "$BIN/heldoutdas" --dads "$DATA/dads" --das "$DATA/droneaudioset" \
    --seed "$s" --out "$OUT/seeds/heldoutdas_s$s.json"
done
cp "$OUT/seeds/heldoutdas_s$FIRST_SEED.json" "$OUT/heldoutdas.json"

CNN_LOCAL=()
if [ -n "${LOCAL_MODELS:-}" ]; then
  echo "== heldout-local (local recordings of unseen drone models) =="
  "$BIN/heldout-local" --dads "$DATA/dads" --positives "$LOCAL_MODELS" \
    --esc50 "$DATA/esc50" --seed "$SEED" --out "$OUT/heldout_local.json"
  CNN_LOCAL=(--models-dir "$LOCAL_MODELS" --esc50 "$DATA/esc50")
else
  echo "== heldout-local SKIPPED: set LOCAL_MODELS=<dir> to run it =="
fi

if [ -n "${XEVAL_POSITIVES:-}" ]; then
  echo "== xeval (DADS -> local cross-dataset set) =="
  XEVAL_NEG=()
  if [ -n "${XEVAL_NEGATIVES:-}" ]; then
    XEVAL_NEG=(--negatives "$XEVAL_NEGATIVES")
  fi
  "$BIN/xeval" --dads "$DATA/dads" --positives "$XEVAL_POSITIVES" "${XEVAL_NEG[@]}" \
    --esc50 "$DATA/esc50" --seed "$SEED" --out "$OUT/xeval.json"
else
  echo "== xeval SKIPPED: set XEVAL_POSITIVES=<dir> to run it =="
fi

for s in "${HELDOUT_SEED_LIST[@]}"; do
  echo "== drone-cnn (upstream mel-CNN baseline, same held-out tests), seed $s =="
  cargo run --release --manifest-path crates/drone-cnn/Cargo.toml -- \
    --dads "$DATA/dads" --das "$DATA/droneaudioset" "${CNN_LOCAL[@]}" \
    --seed "$s" --out "$OUT/seeds/cnn_s$s.json"
done
cp "$OUT/seeds/cnn_s$FIRST_SEED.json" "$OUT/cnn.json"

echo "== robust (augmentation, scored on DroneAudioSet held out) =="
"$BIN/robust" --dads "$DATA/dads" --esc50 "$DATA/esc50" \
  --das "$DATA/droneaudioset" --seed "$SEED" --out "$OUT/robust.json"

echo "== ratesweep =="
"$BIN/ratesweep" --data "$DATA/dads" --seed "$SEED" --out "$OUT/ratesweep.json"

echo "== pareto =="
"$BIN/pareto" --data "$DATA/dads" --seed "$SEED" --out "$OUT/pareto.json"

echo "ALL BENCHMARKS DONE -> $OUT"
