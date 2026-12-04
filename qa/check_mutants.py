"""Re-run chosen mutants from a mutation report against the current tapes.

    python qa/check_mutants.py MUTATION.json ID [ID ...]

Each ID is a mutant id from the report (`src/bigint.rs:30:89:+->-`). The mutant is made
on a copy of the tree (target/ and qa/work/ left out), built, and every main tape
(shadow/*.jsonl) is replayed on it with `pgchangeling replay`. Prints killed or
survived for each.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in report["mutants"]}
    for mid in sys.argv[2:]:
        m = by_id[mid]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "tree"
            shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("target", "work", ".git"))
            f = work / m["file"]
            lines = f.read_text(encoding="utf-8").split("\n")
            ln = lines[m["line"] - 1]
            c = m["col"] - 1
            assert ln[c:c + len(m["original"])] == m["original"], (mid, ln)
            lines[m["line"] - 1] = ln[:c] + m["replacement"] + ln[c + len(m["original"]):]
            f.write_text("\n".join(lines), encoding="utf-8")
            b = subprocess.run(["cargo", "build", "--release", "--quiet", "--bin",
                                "pgchangeling-adapter"], cwd=work, capture_output=True)
            if b.returncode:
                print(f"{mid}: unviable")
                continue
            killed = []
            for tape in sorted((work / "shadow").glob("*.jsonl")):
                r = subprocess.run(["pgchangeling", "replay", str(tape), "--timeout", "60",
                                    "--", str(work / "target/release/pgchangeling-adapter")],
                                   capture_output=True, text=True)
                if r.returncode:
                    killed.append(tape.name)
            print(f"{mid}: {'killed by ' + ', '.join(killed) if killed else 'survived'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
