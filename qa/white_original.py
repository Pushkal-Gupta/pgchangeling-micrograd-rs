"""White-box measurement for pgchangeling-micrograd, with the pgchangeling qa engine.

    uv run --project ../pgchangeling --with graphviz==0.21 python qa/white_original.py

The engine's white-box runner (pgchangeling.qa.white) measures the ported functions of
the original while it replays the tapes, and expects each tape to call those functions
directly. Here the tapes call the JSON wrappers in fuzz/micrograd_calls.py, which build
the graph and call micrograd's methods, so the replay is replaced (only that function):
every call of every tape (shadow/*.jsonl, shadow/layouts/*.jsonl, shadow/qa/*.jsonl)
runs through the wrapper, under coverage.py and then under the engine's instrumenter,
and must give the recorded answer again. Everything else (the CFG, basis paths,
conditions, MC/DC, loops, def-use pairs, static analysis, the report entries) is the
engine's.

The measured functions are every function and method of Code/valueClass.py,
Code/neuralNet.py and Visualize/visualizeGraph.py. Functions nested inside them (the
`_backward` closures, `build_topo` and `build`) are not instrumented by the engine; their
lines and branches are in the statement and branch counts (they lie inside their
parents), and the closures' own decisions and loops are measured separately below with
sys.monitoring and written to qa/white/nested.json.

The results replace the white-box entries in qa/report.json (statement, branch, path,
condition, mcc, mcdc, loop, dataflow, static); the other entries are kept.
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fuzz"))
sys.setrecursionlimit(1000)

import micrograd_calls  # noqa: E402  (puts the original on sys.path)
from pgchangeling import _close, _plain  # noqa: E402
from pgchangeling.qa import cli as qa_cli  # noqa: E402
from pgchangeling.qa import white  # noqa: E402
from pgchangeling.qa.model import QAContext  # noqa: E402
from pgchangeling.qa.spec import load_spec  # noqa: E402

V, N, G = "Code.valueClass:Value", "Code.neuralNet", "Visualize.visualizeGraph"
TARGETS = [f"{V}.{m}" for m in (
    "__init__", "__repr__", "__add__", "__radd__", "__neg__", "__sub__", "__rsub__",
    "__mul__", "__rmul__", "__truediv__", "__rtruediv__", "tanh", "relu", "exp", "__pow__",
    "backward")] + [
    f"{N}:Neuron.__init__", f"{N}:Neuron.__call__", f"{N}:Neuron.parameters",
    f"{N}:Layer.__init__", f"{N}:Layer.__call__", f"{N}:Layer.parameters",
    f"{N}:MLP.__init__", f"{N}:MLP.__call__", f"{N}:MLP.parameters", f"{N}:MLP.zero_grad",
    f"{G}:trace", f"{G}:draw_dot"]


def tape_files() -> list[Path]:
    s = ROOT / "shadow"
    return (sorted(s.glob("*.jsonl")) + sorted((s / "layouts").glob("*.jsonl"))
            + sorted((s / "qa").glob("*.jsonl")))


def replay(_targets: Any, tapes: Any) -> white.Replay:
    """Every call of every tape through the wrapper, checked against what was recorded
    (for a layout-dependent call, against any of the original's answers)."""
    out = white.Replay()
    # The deep-chain calls sit on both sides of Python's recursion limit, which counts
    # the frames on the stack (and counts them differently from one Python version to the
    # next). Under fuzz/record.py, backward() on a chain of 994 nodes works and on 995
    # raises RecursionError; set the limit so the same holds here, at this stack depth.
    # (The calls below are made from this function, as the replay's calls are, so the
    # stack is as deep.)
    for limit in range(900, 1100):
        sys.setrecursionlimit(limit)
        outcome = []
        for n in (994, 995):
            try:
                micrograd_calls.expr([0.5], [["add_c", -1, 1.0]] * (n - 1))
                outcome.append(True)
            except RecursionError:
                outcome.append(False)
        if outcome == [True, False]:
            break
    else:
        raise RuntimeError("no recursion limit reproduces the recorder's depth")
    for tape in tape_files():
        for line in tape.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            call = json.loads(line)
            out.calls += 1
            fn = getattr(micrograd_calls, call["fn"].partition(":")[2])
            try:
                got, err = _plain(fn(*call.get("args", []), **call.get("kwargs", {}))), None
            except Exception as exc:  # noqa: BLE001 - every exception is an answer
                got, err = None, type(exc).__name__
            answers = call.get("answers") or [
                {"error": call["error"]} if call.get("error") else {"result": call["result"]}]
            if any(("error" in a and a["error"] == err) or
                   ("result" in a and err is None and _close(a["result"], got) is None)
                   for a in answers):
                out.reproduced += 1
            elif len(out.differ) < 20:
                out.differ.append(f"{tape.name}: {call['fn']}")
    return out


def nested() -> dict[str, Any]:
    """Lines, branch outcomes and loop iteration classes of the nested functions, with
    sys.monitoring (Python 3.12+), while every tape replays."""
    from Code import valueClass
    from Visualize import visualizeGraph

    mon = sys.monitoring
    tool = mon.PROFILER_ID
    codes: dict[Any, str] = {}
    for mod, label in ((valueClass, "Code/valueClass.py"),
                       (visualizeGraph, "Visualize/visualizeGraph.py")):
        top = compile(Path(mod.__file__).read_text(encoding="utf-8"), mod.__file__, "exec")
        stack = list(top.co_consts)
        while stack:
            c = stack.pop()
            if hasattr(c, "co_code"):
                if c.co_name in ("_backward", "build_topo", "build"):
                    codes[(c.co_filename, c.co_firstlineno, c.co_name)] = label
                stack.extend(x for x in c.co_consts if hasattr(x, "co_code"))
    lines: dict[str, set[int]] = {}
    branches: dict[str, dict[str, set[str]]] = {}
    loops: dict[str, dict[str, int]] = {}
    iters: dict[int, dict[int, int]] = {}

    def key(code: Any) -> str | None:
        label = codes.get((code.co_filename, code.co_firstlineno, code.co_name))
        return f"{label}:{code.co_firstlineno} {code.co_name}" if label else None

    def on_line(code: Any, line: int) -> Any:
        k = key(code)
        if k is None:
            return mon.DISABLE
        lines.setdefault(k, set()).add(line)
        return None

    def on_branch(side: str) -> Any:
        def cb(code: Any, off: int, dest: int) -> Any:
            k = key(code)
            if k is None:
                return mon.DISABLE
            ln = next((ln for s, e, ln in code.co_lines() if s <= off < e), 0)
            branches.setdefault(k, {}).setdefault(f"L{ln}@{off}", set()).add(side)
            if side == "left" and code.co_name in ("build_topo", "build"):
                frame = sys._getframe(1)  # noqa: SLF001
                per = iters.setdefault(id(frame), {})
                per[off] = per.get(off, 0) + 1
            return None
        return cb

    def on_return(code: Any, _off: int, _val: Any) -> Any:
        k = key(code)
        if k is None:
            return mon.DISABLE
        frame = sys._getframe(1)  # noqa: SLF001
        per = iters.pop(id(frame), None)
        counts = list(per.values()) if per else []
        # a body that never ran leaves no left-branch event for the for loop
        n = max(counts) if counts else 0
        cls = "0" if n == 0 else "1" if n == 1 else "2" if n == 2 else "many"
        if code.co_name in ("build_topo", "build"):
            loops.setdefault(k, {"0": 0, "1": 0, "2": 0, "many": 0})[cls] += 1
        return None

    mon.use_tool_id(tool, "qa-nested")
    try:
        mon.register_callback(tool, mon.events.LINE, on_line)
        mon.register_callback(tool, mon.events.BRANCH_LEFT, on_branch("left"))
        mon.register_callback(tool, mon.events.BRANCH_RIGHT, on_branch("right"))
        mon.register_callback(tool, mon.events.PY_RETURN, on_return)
        mon.set_events(tool, mon.events.LINE | mon.events.BRANCH_LEFT |
                       mon.events.BRANCH_RIGHT | mon.events.PY_RETURN)
        rep = replay(None, None)
    finally:
        mon.set_events(tool, 0)
        mon.free_tool_id(tool)
    return {"replayed": rep.calls, "reproduced": rep.reproduced,
            "functions": sorted(set(lines) | set(branches)),
            "lines_run": {k: sorted(v) for k, v in lines.items()},
            "branch_outcomes": {k: {b: sorted(s) for b, s in v.items()}
                                for k, v in branches.items()},
            "loop_iterations": loops}


def main() -> int:
    spec = load_spec(ROOT / "qa" / "spec.toml")
    raw = tomllib.loads((ROOT / "qa" / "spec.toml").read_text(encoding="utf-8"))
    wcfg = raw.get("white", {})
    cfg = {"targets": TARGETS, "original_path": [os.path.relpath(micrograd_calls._SRC, ROOT)],
           "language": spec.package.language, "port_dir": ".",
           "port_cmd": list(spec.package.port_cmd), "port_sources": list(spec.package.port_src),
           **wcfg}
    white.replay_original = replay
    white._tapes = lambda ctx: tape_files()  # noqa: SLF001
    ctx = QAContext(root=ROOT, port_cmd=[str(ROOT / c) if c.startswith("target/") else c
                                         for c in spec.package.port_cmd])
    results = white.run(cfg, ctx)
    nest = nested()
    (ROOT / "qa" / "white").mkdir(exist_ok=True)
    (ROOT / "qa" / "white" / "nested.json").write_text(json.dumps(nest, indent=1) + "\n",
                                                       encoding="utf-8")
    n_loops = nest["loop_iterations"]
    note = (" Nested functions (measured with sys.monitoring, qa/white/nested.json): "
            + "; ".join(f"{k}: loop entries by iterations {v}" for k, v in n_loops.items())
            + ". " + "; ".join(f"{k}: branch outcomes "
                               + ", ".join(f"{b} {'+'.join(s)}" for b, s in v.items())
                               for k, v in nest["branch_outcomes"].items()) + ".")
    for r in results:
        if r.id in ("loop", "branch", "condition"):
            r.notes = (r.notes + note).strip()
    old = qa_cli.load_report(ctx.qa_dir)
    merged = qa_cli.merge(old, results)
    tools = dict(old.tools) if old else {}
    tools.update(ctx.tools)
    rep = qa_cli.build_report(spec, merged, tools)
    qa_cli.write_report(ctx.qa_dir, rep)
    for r in results:
        state = "n/a" if not r.applies else "ok" if r.ok else "FAIL"
        print(f"{r.id:<11} {state:<5} {r.metric.name}: {r.metric.hit} of {r.metric.total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
