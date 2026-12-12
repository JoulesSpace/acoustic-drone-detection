#!/usr/bin/env bash
# Build the in-browser demo:
#   1. crates/drone-wasm -> wasm32-unknown-unknown -> wasm-bindgen -> web/src/wasm/
#   2. web/ (Vite + React) -> web/dist/   (static, GitHub Pages-ready)
#   3. headless smoke test: Node loads the wasm and scores the example clips
#
# Default: everything runs in Docker (docker/Dockerfile.web), nothing is
# installed on the host. Flags:
#   --serve      after building, serve web/dist on http://localhost:8080
#   --no-docker  run the steps directly (CI: needs rustup target
#                wasm32-unknown-unknown, wasm-bindgen-cli and node on PATH)
set -euo pipefail
cd "$(dirname "$0")/.."

SERVE=0
DOCKER=1
for a in "$@"; do
  case "$a" in
    --serve) SERVE=1 ;;
    --no-docker) DOCKER=0 ;;
    *) echo "unknown flag: $a" >&2; exit 2 ;;
  esac
done

wasm_step() {
  local target="${CARGO_TARGET_DIR:-crates/drone-wasm/target}"
  cargo build --release --target wasm32-unknown-unknown --manifest-path crates/drone-wasm/Cargo.toml
  rm -rf web/src/wasm
  wasm-bindgen --target web --out-dir web/src/wasm \
    "$target/wasm32-unknown-unknown/release/drone_wasm.wasm"
  echo "wasm: $(wc -c < web/src/wasm/drone_wasm_bg.wasm) bytes"
}

web_step() {
  ( cd web && npm ci --no-audit --no-fund && npm run build && npm run smoke )
}

if [ "$DOCKER" -eq 0 ]; then
  wasm_step
  web_step
else
  # Git Bash on Windows: stop MSYS from rewriting /work-style paths, and hand
  # docker a Windows path for the bind mount.
  export MSYS_NO_PATHCONV=1
  ROOT="$(pwd -W 2>/dev/null || pwd)"
  docker build -q -f docker/Dockerfile.web --target wasm -t drone-web:wasm docker >/dev/null
  docker build -q -f docker/Dockerfile.web --target node -t drone-web:node docker >/dev/null
  docker run --rm --network bridge -v "$ROOT":/work -w /work \
    -v drone-web_cargo-registry:/usr/local/cargo/registry -v drone-web_target:/target \
    -e CARGO_TARGET_DIR=/target drone-web:wasm \
    bash -c "$(declare -f wasm_step); wasm_step"
  # node_modules lives in a named volume so Linux binaries never land in the
  # (possibly Windows) working tree.
  docker run --rm --network bridge -v "$ROOT":/work -w /work \
    -v drone-web_node-modules:/work/web/node_modules drone-web:node \
    bash -c "$(declare -f web_step); web_step"
fi
echo "built: web/dist/"

if [ "$SERVE" -eq 1 ]; then
  echo "serving web/dist on http://localhost:8080 (Ctrl-C to stop)"
  docker run --rm $( [ -t 0 ] && echo -it ) -p 8080:8080 -v "${ROOT:-$(pwd)}/web/dist":/srv:ro -w /srv \
    drone-web:node npx --yes http-server@14.1.1 -p 8080 -c-1 .
fi
