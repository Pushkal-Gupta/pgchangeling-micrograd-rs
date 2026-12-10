"""Check the fresh-input report's explained groups against the Recorder's own context.

    python qa/fresh_check.py shadow/fresh.json

`pgchangeling fresh` records each call by calling the wrapper in fuzz/micrograd_calls.py
directly. Every tape in shadow/ was recorded through the Recorder, whose wrapper adds one
frame, and the port's recursion limit follows the tapes. On a graph one level from the
limit the two contexts give different answers, and qa/fresh-explain.json accepts that
group. This script keeps the acceptance honest: it records every call the report shows for
an accepted group (the shrunk reproducer and the examples) through the Recorder with
fuzz/record.py, under three memory layouts, and fails unless the port's answer is one of
the answers the original gives there. It also fails when the report was not made on the
reference Python, 3.11.4.

Needs MICROGRAD_SRC (a checkout of micrograd at a0e1b7a) and the pgchangeling recorder,
in the Python that runs it.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = "3.11.4"
PADS = (0, 7, 133)


def _answer(entry: dict) -> str:
    if "error" in entry:
        return str(entry["error"])
    return "result"


def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    accepted = json.loads((ROOT / "qa" / "fresh-explain.json").read_text(encoding="utf-8"))
    reasons = {a["reason"] for a in accepted}
    python = report.get("reference", {}).get("python")
    if python != REFERENCE:
        print(f"fresh_check: the report was made on Python {python}, not {REFERENCE}")
        return 1
    calls = []
    for g in report.get("groups", []):
        if not g.get("explained") or g.get("reason") not in reasons:
            continue
        for c in [g["reproducer"], *g.get("examples", [])]:
            calls.append({"fn": g["fn"].split(":")[-1], "args": c["args"],
                          "kwargs": c["kwargs"], "port": _answer(c["port"])})
    if not calls:
        print("fresh_check: no accepted group in the report, nothing to check")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        plan = Path(tmp) / "plan.jsonl"
        plan.write_text("".join(json.dumps({k: c[k] for k in ("fn", "args", "kwargs")}) + "\n"
                                for c in calls), encoding="utf-8")
        seen: list[set[str]] = [set() for _ in calls]
        for pad in PADS:
            out = Path(tmp) / f"pad{pad}.jsonl"
            subprocess.run([sys.executable, str(ROOT / "fuzz" / "record.py"), str(plan),
                            str(out), "--pad", str(pad)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").split("\n")
                    if line.strip()]
            if len(rows) != len(calls):
                print(f"fresh_check: recorded {len(rows)} of {len(calls)} calls")
                return 1
            for i, row in enumerate(rows):
                seen[i].add(str(row["error"]) if row.get("error") else "result")
    bad = [i for i, c in enumerate(calls) if c["port"] not in seen[i]]
    for i, c in enumerate(calls):
        ops = len(c["args"][1]) if len(c["args"]) > 1 and isinstance(c["args"][1], list) else 0
        print(f"fresh_check: call {i + 1} ({ops} ops): port {c['port']}, original through "
              f"the Recorder {sorted(seen[i])}{'  DIFFERS' if i in bad else ''}")
    if bad:
        print(f"fresh_check: {len(bad)} of {len(calls)} accepted calls differ from the "
              "original as the Recorder records it")
        return 1
    print(f"fresh_check: all {len(calls)} accepted calls give the original's answer "
          "through the Recorder")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
