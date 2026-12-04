"""Split out the calls whose answer depends on memory layout.

    python fuzz/layouts.py RECORDED.jsonl ALT1.jsonl [ALT2.jsonl ...] \\
        --tape OUT.jsonl --layouts OUT.layouts.jsonl

Each ALT is the same plan recorded again with `record.py --pad N`. micrograd keeps a
node's children in a set, whose order follows memory addresses, and sums gradients in
that order, so an ill-conditioned call can give answers that differ beyond the replay
tolerance from one layout to another. Such a call has no single right answer:

- OUT.jsonl gets every other call of RECORDED, unchanged and in order;
- OUT.layouts.jsonl gets one line per layout-dependent call: the call as recorded
  ("fn", "args", "kwargs", "result", "error"), its line in RECORDED ("line"), and
  "answers": every distinct answer the original gave ({"result": ...} or {"error": ...}),
  RECORDED's first.

tests/tapes.rs replays both; a port's answer to a layout-dependent call matches when it
matches any of the original's answers.
"""

from __future__ import annotations

import argparse
import json
import sys

from pgchangeling import _close, load_tape


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("recorded")
    p.add_argument("alts", nargs="+")
    p.add_argument("--tape", required=True)
    p.add_argument("--layouts", required=True)
    a = p.parse_args()
    main_tape = load_tape(a.recorded)
    alts = [load_tape(x) for x in a.alts]
    keep: list[str] = []
    dep: list[str] = []
    for i, call in enumerate(main_tape):
        answers = [(call.error, call.result)]
        for alt in alts:
            other = alt[i]
            if other.fn != call.fn or other.args != call.args or other.kwargs != call.kwargs:
                print(f"line {i}: an alternate records a different call", file=sys.stderr)
                return 1
            if not any(e == other.error and (e is not None or _close(r, other.result) is None)
                       for e, r in answers):
                answers.append((other.error, other.result))
        if len(answers) == 1:
            keep.append(call.model_dump_json())
        else:
            row = json.loads(call.model_dump_json())
            row["line"] = i
            row["answers"] = [{"error": e} if e is not None else {"result": r}
                              for e, r in answers]
            dep.append(json.dumps(row, separators=(",", ":")))
    with open(a.tape, "w", encoding="utf-8") as f:
        f.write("".join(x + "\n" for x in keep))
    with open(a.layouts, "w", encoding="utf-8") as f:
        f.write("".join(x + "\n" for x in dep))
    print(f"{a.tape}: {len(keep)} calls; {a.layouts}: {len(dep)} layout-dependent",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
