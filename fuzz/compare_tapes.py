"""Check a tape recorded again against the one in shadow/.

    python fuzz/compare_tapes.py RECORDED.jsonl shadow/T.jsonl shadow/layouts/T.jsonl

RECORDED is the whole plan recorded again (before fuzz/layouts.py splits it). Line i of
it must be the same call as line i of the shadow tape with the layout-dependent calls put
back in place, and give the same answer: the same exception type, or a result within the
replay tolerance; for a layout-dependent call, any of the answers listed. Byte-for-byte
equality is not expected: gradients are summed in an order that follows memory addresses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pgchangeling import _close


def rows(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]


def main() -> int:
    rec, kept, dep = rows(sys.argv[1]), rows(sys.argv[2]), rows(sys.argv[3])
    full: list[dict] = []
    deps = {d["line"]: d for d in dep}
    it = iter(kept)
    for i in range(len(kept) + len(dep)):
        full.append(deps[i] if i in deps else next(it))
    if len(full) != len(rec):
        print(f"{sys.argv[1]}: {len(rec)} calls, the shadow tape has {len(full)}")
        return 1
    bad = 0
    for i, (r, s) in enumerate(zip(rec, full, strict=True)):
        if (r["fn"], r["args"], r["kwargs"]) != (s["fn"], s["args"], s["kwargs"]):
            print(f"line {i}: a different call")
            return 1
        answers = s.get("answers") or [
            {"error": s["error"]} if s.get("error") else {"result": s["result"]}]
        ok = any(("error" in a and a["error"] == r["error"]) or
                 ("result" in a and r["error"] is None and
                  _close(a["result"], r["result"]) is None) for a in answers)
        if not ok:
            bad += 1
            if bad <= 5:
                print(f"line {i}: {r['fn']} answers differently")
    print(f"{sys.argv[2]}: {len(rec) - bad} of {len(rec)} calls answer as recorded")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
