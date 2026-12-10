#!/bin/sh
# Reproduce the proof in shadow/verification.json.
#
#   ./verify.sh          run the unit tests, the README example and every tape (cargo
#                        test), and check each tape's SHA-256 and call count against
#                        shadow/verification.json
#   ./verify.sh --full   also record the five tapes again from the original (micrograd at
#                        a0e1b7a) in a fresh environment, and require every call to
#                        answer as the tape in shadow/ says (within
#                        the replay tolerance; see README, "Answers that depend on memory
#                        layout"), then print the original's coverage, then run the
#                        release gate's fresh-input stage (qa/fresh_spec.py) on Python
#                        3.11.4 and require it to pass
#
# The quick check needs cargo and python3. --full also needs uv, git and network access.
# It installs the recorder named by PGCHANGELING_SPEC (default: the pgchangeling checkout
# next to this repository). `pgchangeling==0.3.0` from PyPI records the tapes but has no
# fresh stage, so that last step needs the checkout.
set -eu
cd "$(dirname "$0")"
here=$(pwd)

cargo test --release
cargo test -q --release --test tapes -- --nocapture | grep "calls match"

python3 - <<'PY'
import hashlib, json
v = json.load(open("shadow/verification.json"))
bad = 0
# The tapes, and the calls kept apart as known differences (they never count as matched).
for t in v["tapes"] + [d for d in v.get("divergences", []) if "file" in d]:
    data = open(t["file"], "rb").read()
    calls = data.count(b"\n")
    ok = hashlib.sha256(data).hexdigest() == t["sha256"] and calls == t["calls"]
    print(f"{t['file']}: {calls} calls, {'hash matches' if ok else 'DIFFERS from verification.json'}")
    bad += not ok
raise SystemExit(bad)
PY

[ "${1:-}" = "--full" ] || exit 0

recorder="${PGCHANGELING_SPEC:-$here/../pgchangeling}"
work="${TMPDIR:-/tmp}/pgchangeling-micrograd-verify"
rm -rf "$work"
mkdir -p "$work/alt"
git -c advice.detachedHead=false clone -q https://github.com/Pushkal-Gupta/micrograd "$work/micrograd"
git -C "$work/micrograd" checkout -q a0e1b7a93d08778015e2577c84dbb982d0638a95
uv venv -q --python 3.11.4 "$work/venv"
py="$work/venv/bin/python"
uv pip install -q --python "$py" coverage==7.18.0 graphviz==0.21 "$recorder"
export MICROGRAD_SRC="$work/micrograd"

# The suite plan needs demo.ipynb's dataset: numpy and scikit-learn, on a newer Python.
uv run -q --no-project --python 3.14 --with numpy==2.5.5 --with scikit-learn==1.9.1 \
    python fuzz/gen_suite.py "$work/suite-plan.jsonl" "$work/long-plan.jsonl"
python3 fuzz/gen_random.py "$work/random-plan.jsonl" 10000 20261203
python3 fuzz/edge_cases.py "$work/edge-plan.jsonl"
python3 fuzz/gen_random.py "$work/holdout-plan.jsonl" 20000 7

# The depth tape's plan is its own calls, in the order they were recorded: three graphs
# from an independent audit, then fuzz/gen_depth.py's chains (seed 99173, 400), skip (25)
# and mix (seed 60601, 240) plans, less the two in shadow/known/depth.jsonl.
python3 - "$work/depth-plan.jsonl" <<'PLAN'
import json, sys
keep = [json.loads(l) for l in open("shadow/depth.jsonl")]
dep = {r["line"]: r for r in map(json.loads, open("shadow/layouts/depth.jsonl"))}
rows, it = [], iter(keep)
for i in range(len(keep) + len(dep)):
    c = dep.get(i) or next(it)
    rows.append({"fn": c["fn"].split(":")[-1], "args": c["args"], "kwargs": c["kwargs"]})
open(sys.argv[1], "w").write("".join(json.dumps(r) + "\n" for r in rows))
PLAN

for t in suite random edge holdout; do
    "$py" fuzz/record.py "$work/$t-plan.jsonl" "$work/$t.jsonl" --coverage
    "$py" fuzz/compare_tapes.py "$work/$t.jsonl" "shadow/$t.jsonl" "shadow/layouts/$t.jsonl"
done
# Without the coverage probe: it takes stack depth, and these graphs sit at the limit.
# Reported, not required: a graph that answered alike under the ten recorded layouts can
# still answer the other way under a new one (README, on backward()).
"$py" fuzz/record.py "$work/depth-plan.jsonl" "$work/depth.jsonl"
"$py" fuzz/compare_tapes.py "$work/depth.jsonl" shadow/depth.jsonl shadow/layouts/depth.jsonl \
    || echo "shadow/depth.jsonl: the calls above answered differently in this layout"
python3 - "$work" <<'PY'
import json, sys
for t in ("suite", "random", "edge", "holdout"):
    r = json.load(open(f"{sys.argv[1]}/{t}.coverage.json"))
    print(f"{t}: lines {r['lines'][0]} of {r['lines'][1]}, branches {r['branches'][0]} of {r['branches'][1]}")
PY

# The fresh-input stage: calls no tape holds, recorded from the original through the
# Recorder at the tapes' depth (CALLER_FRAMES = 1 in the spec), a new seed each run.
cargo build --release --quiet --bin pgchangeling-adapter
"$work/venv/bin/pgchangeling" fresh qa/fresh_spec.py --out "$work/fresh.json" \
    -- target/release/pgchangeling-adapter
