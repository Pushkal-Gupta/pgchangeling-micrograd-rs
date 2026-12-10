#!/bin/sh
# Run every release-testing technique for the crate and write qa/report.json and
# qa/REPORT.md, with the pgchangeling qa engine (PGCHANGELING: its checkout, default the one
# next to this repository).
#
#   qa/run.sh
#
# Black-box and gray-box techniques run in `pgchangeling qa run`; mutation in
# `pgchangeling mutate` on a sample of 300 mutants (seed 1), the survivors then run against
# the crate's own unit and doc tests (qa/unit_kills.py) and classified by qa/survivors.py;
# the white-box ones in qa/white_original.py (see that file for why); then `qa check`.
set -eu
cd "$(dirname "$0")/.."
harness="${PGCHANGELING:-$PWD/../pgchangeling}"
[ -d qa/work/micrograd ] || {
    git clone -q https://github.com/Pushkal-Gupta/micrograd.git qa/work/micrograd
    git -C qa/work/micrograd checkout -q a0e1b7a93d08778015e2577c84dbb982d0638a95
}
cargo build --release --quiet
run() { uv run -q --project "$harness" --with graphviz==0.21 "$@"; }
run pgchangeling qa run --only ep,bva,decision,state,usecase,errorguess,pairwise,oat,fuzz,pattern
run pgchangeling mutate --src 'src/*.rs' --src src/bin/pgchangeling-adapter.rs \
    --ignore .git --ignore target --ignore qa \
    --tape shadow/suite.jsonl --tape shadow/random.jsonl --tape shadow/edge.jsonl \
    --tape shadow/holdout.jsonl --tape shadow/depth.jsonl \
    --build "cargo build --release --quiet --bin pgchangeling-adapter" \
    -j 10 --timeout 60 --sample 300 --seed 1 --out qa/work/mutation.json \
    -- target/release/pgchangeling-adapter > qa/work/mutation.txt
python3 qa/unit_kills.py qa/work/mutation.json qa/work/unit_kills.json
run python qa/survivors.py qa/work/mutation.json qa/work/unit_kills.json
uv run -q --no-project --python 3.14 --with-editable "$harness" --with graphviz==0.21 \
    --with coverage==7.18.0 python qa/white_original.py
run pgchangeling qa run --only regression,matrix,artifact,security
run pgchangeling qa check
