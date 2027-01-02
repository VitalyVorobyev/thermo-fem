#!/bin/sh
# Build the demo of the book into book/src/demo. Needs wasm-bindgen from .tools.
# Usage: build_demo.sh [--test]   (--test also compares it with the command line, in Node)
set -eu
cd "$(dirname "$0")/.."
target=${CARGO_TARGET_DIR:-target}
cargo build --locked --profile browser --target wasm32-unknown-unknown -p thermo-fem-wasm
wasm-bindgen --target web --no-typescript --remove-name-section --remove-producers-section \
    --out-dir book/src/demo/pkg "$target/wasm32-unknown-unknown/browser/thermo_fem_wasm.wasm"
cp validation/reference/bonded_board/mesh.msh book/src/demo/board.msh
if [ "${1:-}" = --test ]; then
    cargo build --locked --release -p thermo-fem-cli
    node crates/thermo-fem-wasm/tests/compare.mjs "$target/release/thermo-fem"
fi
