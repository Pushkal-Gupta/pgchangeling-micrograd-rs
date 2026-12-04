"""Record a tape: run a plan of calls on micrograd through the PGchangeling recorder.

A plan is a JSON-lines file of calls, {"fn": "<name in micrograd_calls.py>", "args": [...],
"kwargs": {...}}, written by gen_suite.py, gen_random.py or edge_cases.py. Each call runs
once, inside the recorder, which keeps its arguments and its result or the type of the
exception it raised. With --coverage, the recorder's probe (coverage.py in branch mode)
measures micrograd's Code.valueClass, Code.neuralNet and Visualize.visualizeGraph inside
the recorded calls and while micrograd_calls.py imports them, and writes
OUT.coverage.json next to the tape. The tape is the same either way.

    MICROGRAD_SRC=/path/to/micrograd python fuzz/record.py PLAN.jsonl OUT.jsonl [--coverage]
        [--pad N]

--pad N allocates N Value objects before the first call and keeps them, which moves every
later Value to other addresses. micrograd keeps a node's children in a set, whose order
follows addresses, and gradients are summed in that order, so a few ill-conditioned calls
give a different answer under another layout (fuzz/layouts.py collects them).

The recorder (the pgchangeling package) must be importable, and graphviz (the Python
package) for the draw calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCOPE = ["Code.valueClass", "Code.neuralNet", "Visualize.visualizeGraph"]

from pgchangeling import Recorder, cover, save_tape  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("plan")
    p.add_argument("out")
    p.add_argument("--coverage", action="store_true")
    p.add_argument("--pad", type=int, default=0)
    a = p.parse_args()
    src = os.environ.get("MICROGRAD_SRC")
    if not src:
        print("set MICROGRAD_SRC to a checkout of the original micrograd", file=sys.stderr)
        return 2
    sys.setrecursionlimit(1000)  # Python's default, stated so the deep cases are fixed
    plan = [json.loads(line) for line in
            Path(a.plan).read_text(encoding="utf-8").split("\n") if line.strip()]
    probe = cover.CoverageProbe(SCOPE) if a.coverage else None
    sys.path.insert(0, src)
    sys.path.insert(0, str(HERE))
    with probe.during() if probe else nullcontext():  # the import counts, as in `record`
        import micrograd_calls
        import Visualize.visualizeGraph  # noqa: F401

    from Code.valueClass import Value

    padding = [Value(0.0) for _ in range(a.pad)]
    with Recorder([f"micrograd_calls:{fn}" for fn in micrograd_calls.FUNCTIONS],
                  around=probe.during if probe else None) as rec:
        for call in plan:
            fn = getattr(micrograd_calls, call["fn"])
            try:
                fn(*call.get("args", []), **call.get("kwargs", {}))
            except Exception:
                pass
    del padding
    save_tape(a.out, rec.calls)
    errors = sum(c.error is not None for c in rec.calls)
    print(f"recorded {len(rec.calls)} call(s) ({errors} raised), skipped {rec.skipped}",
          file=sys.stderr)
    if probe is not None:
        report = probe.report()
        cover.write_report(cover.coverage_path(a.out), report)
        print(f"coverage: lines {report['lines'][0]} of {report['lines'][1]}, branches "
              f"{report['branches'][0]} of {report['branches'][1]}", file=sys.stderr)
    return 0 if rec.skipped == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
