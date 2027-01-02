#!/bin/sh
# Shipped code and user documentation must not refer to planning items.
# Usage: check_wording.sh [path...]   (default: everything users can see)
cd "$(dirname "$0")/.." || exit 2
[ $# -gt 0 ] || set -- crates validation/src validation/tests validation/cases validation/run_reference.py book/src README.md
pattern='\b(milestones?|roadmap|backlog|sprint|TODO|FIXME|phase [0-9]+|(issue|PR|ticket) ?#[0-9]+)\b'
# The environment of the Python tools is not ours.
if grep -rnEiI --exclude-dir=.venv "$pattern" "$@"; then
    echo "error: planning references found above; describe behaviour instead" >&2
    exit 1
fi
