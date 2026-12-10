"""Run the crate's own unit and doc tests on every survivor of a mutation run.

    python qa/unit_kills.py qa/work/mutation.json qa/work/unit_kills.json

`pgchangeling mutate` judges a mutant by the tapes alone. A survivor that the crate's
own tests (`cargo test --lib` and `cargo test --doc`) fail on is not a survivor: it is
killed, and must not be classified as equivalent. For each survivor the mutant is made on
a copy of the tree (target/, qa/work/ and .git left out) and both test runs are made;
the output maps each survivor's id to "killed" (with the failing run) or "survived".
qa/survivors.py reads it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_one(m: dict) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "tree"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("target", "work", ".git"))
        f = work / m["file"]
        lines = f.read_text(encoding="utf-8").split("\n")
        ln = lines[m["line"] - 1]
        c = m["col"] - 1
        assert ln[c:c + len(m["original"])] == m["original"], (m["id"], ln)
        lines[m["line"] - 1] = ln[:c] + m["replacement"] + ln[c + len(m["original"]):]
        f.write_text("\n".join(lines), encoding="utf-8")
        env = {**os.environ, "CARGO_TARGET_DIR": str(Path(tmp) / "target")}
        for what in ("--lib", "--doc"):
            r = subprocess.run(["cargo", "test", "--release", "--quiet", what], cwd=work,
                               env=env, capture_output=True, text=True, timeout=900)
            if r.returncode:
                return m["id"], f"killed by cargo test {what}"
    return m["id"], "survived"


def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    survivors = [m for m in report["mutants"] if m["status"] == "survived"]
    with ThreadPoolExecutor(max_workers=int(os.environ.get("JOBS", "6"))) as pool:
        results = dict(pool.map(run_one, survivors))
    Path(sys.argv[2]).write_text(json.dumps(results, indent=1, sort_keys=True) + "\n",
                                 encoding="utf-8")
    killed = sum(v != "survived" for v in results.values())
    print(f"{len(results)} survivor(s): {killed} killed by the crate's own tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
