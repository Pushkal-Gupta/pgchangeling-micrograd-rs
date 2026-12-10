#!/bin/sh
# The fresh-input stage of the release gate for this port.
#
#   PYTHON=/path/to/python3.11.4 MICROGRAD_SRC=/path/to/micrograd qa/fresh.sh [OUT]
#
# PYTHON is Python 3.11.4 (the reference this port follows) with pgchangeling and graphviz
# 0.21 installed; MICROGRAD_SRC is a checkout of micrograd at a0e1b7a. The spec is
# pgchangeling's examples/fresh/micrograd.py (SPEC, default: the pgchangeling checkout
# next to this repository). It runs `pgchangeling fresh` with the accepted group in
# qa/fresh-explain.json, writes the report to OUT (default shadow/fresh.json), and then
# qa/fresh_check.py records each call shown for that group through the Recorder again and
# fails unless the original gives the port's answer there.
set -eu
cd "$(dirname "$0")/.."
python="${PYTHON:-python3}"
spec="${SPEC:-$PWD/../pgchangeling/examples/fresh/micrograd.py}"
out="${1:-shadow/fresh.json}"
: "${MICROGRAD_SRC:?set MICROGRAD_SRC to a checkout of micrograd at a0e1b7a}"
export MICROGRAD_SRC MICROGRAD_WRAPPERS="$PWD/fuzz"
cargo build --release --quiet --bin pgchangeling-adapter
"$python" -m pgchangeling.cli fresh "$spec" --explain qa/fresh-explain.json --out "$out" \
    -- target/release/pgchangeling-adapter
"$python" qa/fresh_check.py "$out"
