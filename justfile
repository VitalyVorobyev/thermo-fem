python := "crates/thermo-fem-py"
export PATH := justfile_directory() / ".tools/bin:" + env("PATH")

# List available commands
default:
    @just --list

# Everything a change must pass before it is committed
verify: check test python book

# Static checks, in parallel
[parallel]
check: fmt-check clippy doc deny wording bib-offline python-check

fmt-check:
    cargo fmt --all --check

clippy:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

deny:
    cargo deny --log-level error check

# No planning references in shipped code or user documentation
wording:
    scripts/check_wording.sh

# Citations resolve inside the book and were verified earlier
bib-offline:
    python3 scripts/check_bib.py --offline

# Verify new or changed bibliography entries online
bib:
    python3 scripts/check_bib.py

# Format the code
fmt:
    cargo fmt --all

# Style and types of the Python package
python-check: python-tools
    cd {{python}} && uv run --no-sync ruff format --check --quiet .
    cd {{python}} && uv run --no-sync ruff check --quiet .
    cd {{python}} && uv run --no-sync mypy
    cd {{python}} && uv run --no-sync pyright

# Build, install and test the Python package, without slow tests unless there are other arguments for pytest
python *args: python-tools
    cargo build --release -p thermo-fem-cli
    cd {{python}} && rm -rf dist && uv run --no-sync maturin build --release --quiet --out dist
    cd {{python}} && uv pip install --quiet --reinstall --no-deps dist/*.whl
    cd {{python}} && uv run --no-sync python -m mypy.stubtest thermo_fem._native
    cd {{python}} && uv run --no-sync mypy --config-file tests/sample/pyproject.toml tests/sample
    cd {{python}} && uv run --no-sync pyright --project tests/sample
    cd {{python}} && THERMO_FEM_PROGRAM="${CARGO_TARGET_DIR:-{{justfile_directory()}}/target}/release/thermo-fem" uv run --no-sync pytest --quiet {{ if args == "" { "-m 'not slow'" } else { args } }}

[private]
python-tools:
    cd {{python}} && uv sync --quiet --locked --no-install-project --inexact

# Fast tests (target: under a minute); extra arguments go to cargo test
test *args:
    cargo test --workspace {{args}}

# Fast and slow tests (slow ones are marked #[ignore])
test-full *args:
    cargo test --workspace {{args}} -- --include-ignored

# All tests of the Python package, also slow ones
python-full: (python "-m ''")

# Build the packages as they would be published, without publishing them
package:
    cargo package --workspace --exclude validation --exclude thermo-fem-py --exclude thermo-fem-wasm

# Time of a large elastic problem and speed-up of the assembly by threads; needs 4 GB of memory and a quiet computer
bench *args:
    cargo run --release --package validation --example benchmark -- {{args}}

# API documentation, warnings are errors
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Build the book and check that math and citations rendered
book: demo
    mdbook build book
    python3 scripts/check_book.py

# Serve the book locally
book-serve: demo
    mdbook serve book --open

# Read VTU output back with meshio
vtu:
    cargo run -q -p validation --example write_vtu validation/out/vtu
    cd validation && pixi run -q python check_vtu.py out/vtu

# Re-run CalculiX and compare with the committed references (all cases by default), and check VTU output
parity *cases: vtu
    cd validation && pixi run -q python run_reference.py {{cases}}

# Regenerate committed reference data for the given cases
parity-update +cases:
    cd validation && pixi run -q python run_reference.py {{cases}} --update

# Build the demo of the book and compare it with the command line
demo:
    scripts/build_demo.sh --test

# Install pinned tools: mdBook with plugins into .tools, CalculiX and Gmsh through pixi
tools:
    cargo install --locked --root .tools mdbook@0.5.4 mdbook-katex@0.10.0 mdbook-bib@0.5.3 wasm-bindgen-cli@0.2.132
    cd validation && pixi install
