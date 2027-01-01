export PATH := justfile_directory() / ".tools/bin:" + env("PATH")

# List available commands
default:
    @just --list

# Everything a change must pass before it is committed
verify: check test book

# Static checks, in parallel
[parallel]
check: fmt-check clippy doc deny wording bib-offline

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

# Fast tests (target: under a minute); extra arguments go to cargo test
test *args:
    cargo test --workspace {{args}}

# Fast and slow tests (slow ones are marked #[ignore])
test-full *args:
    cargo test --workspace {{args}} -- --include-ignored

# Build the packages as they would be published, without publishing them
package:
    cargo package --workspace --exclude validation

# Time of a large elastic problem and speed-up of the assembly by threads; needs 4 GB of memory and a quiet computer
bench *args:
    cargo run --release --package validation --example benchmark -- {{args}}

# API documentation, warnings are errors
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Build the book and check that math and citations rendered
book:
    mdbook build book
    python3 scripts/check_book.py

# Serve the book locally
book-serve:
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

# Install pinned tools: mdBook with plugins into .tools, CalculiX and Gmsh through pixi
tools:
    cargo install --locked --root .tools mdbook@0.5.4 mdbook-katex@0.10.0 mdbook-bib@0.5.3
    cd validation && pixi install
