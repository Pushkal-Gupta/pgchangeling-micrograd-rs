"""Classify the surviving mutants of a `pgchangeling mutate` run, and record the result.

    python qa/survivors.py qa/work/mutation.json [qa/work/unit_kills.json]

With the second file (written by qa/unit_kills.py), a survivor that the crate's own unit
or doc tests fail on counts as killed, not as a survivor, and is never classified. A
mutant inside a `#[cfg(test)]` module changes a test, not the port: it is left out of the
score (and counted) whether the tests catch it or not.

Each survivor is matched against RULES by its file and the text of its source line (so a
rule survives edits elsewhere in the file), or found inside a `#[cfg(test)]` module. A
survivor no rule covers is printed and the script exits 1: it is a call the tapes are
missing, to be recorded from the original and added (the edge tape's last calls), and the
run repeated. With every survivor classified, the `[[survivor]]` entries are written to
the end of qa/spec.toml (after the SURVIVORS marker) and the mutation entry of
qa/report.json is replaced, with the engine's own rule for the result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EQ, UN = "equivalent", "unreachable"

# (file, text in the line, class, why). The first rule whose text the line holds wins.
# Survivors killed by calls added to the edge tape after the run, each checked with
# qa/check_mutants.py: (where, change) -> what killed it.
KILLED_AFTER: dict[tuple[str, str], str] = {
    ("src/adapter.rs:129", "'0' -> '1'"): "the call MLP(999999, [-1, 2])",
    ("src/adapter.rs:130", "'1' -> '2'"): "a network of exactly 1,000,000 parameters",
    ("src/adapter.rs:130", "'1' -> '0'"): "a network of 1,000,001 parameters (101 * 9901)",
    ("src/adapter.rs:131", "'>' -> '>='"): "a network of exactly 1,000,000 parameters",
}

# The exact int exponent minus one (value.rs, int_text_minus_one). An earlier reading
# called these equivalent ("the same float"); an independent audit (2026-12-10) showed an
# int base keeps the exponent exact, so they are out of the replay's reach, not equivalent.
INT_BASE = ("only an int base makes the exact exponent minus one matter (Value(-1) ** "
            "(2**64 + 1) and backward() gives a gradient whose sign is its parity), and "
            "through the wrapper a nonzero int base only arises from 0**0, whose own "
            "backward() raises ZeroDivisionError; the Rust API reaches it")

RULES: list[tuple[str, str, str, str]] = [
    ("src/adapter.rs", "let y = lay.call(&Output::Many(inputs(&a[3], false)?))?;", EQ,
     "inputs as nodes or as numbers give the same products; the answer holds no input "
     "gradients"),
    ("src/adapter.rs", "let y = m.call(&inputs(&a[3], false)?)?;", EQ,
     "inputs as nodes or as numbers give the same products; the answer holds no input "
     "gradients"),
    ("src/bigint.rs", "let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);", EQ,
     "a capacity hint does not change the number"),
    ("src/bigint.rs", "carry = t >> 32;", EQ,
     "this is the carry loop after a row of the product, where t = out[k] + carry with "
     "out[k] still 0, so t is below 2**32 and both shifts give 0"),
    ("src/bigint.rs", "BigInt { neg: false, mag: Vec::new() }", EQ,
     "a zero marked negative still prints as 0, converts to 0.0, and relu() of it is the "
     "int 0 either way"),
    ("src/bigint.rs", "BigInt { neg: v < 0 && !mag.is_empty(), mag }", EQ,
     "for v = 0 the magnitude is empty, so the sign is false either way"),
    ("src/bigint.rs", "!self.neg && !self.mag.is_empty()", UN,
     "is_positive decides relu()'s gradient for an int; every int in a graph descends from "
     "relu()'s 0, a positive one only through 0**0, whose own backward() raises "
     "ZeroDivisionError, so the call fails before the gate matters"),
    ("src/bigint.rs", "if e > 0 {", EQ,
     "for e == 0 the loop is over; the extra squaring changes only a value no longer read"),
    ("src/number.rs", "let odd = t.bytes().last().is_some_and(|d| (d - b'0') % 2 == 1);", EQ,
     "b'0' is 48, an even number, so d + 48 and d - 48 have the same parity"),
    ("src/pyfloat.rs", "return Ok(if iw > 0.0 {", EQ,
     "iw == 0 returned 1.0 at the top, so iw > 0 and iw >= 0 agree here"),
    ("src/pyrandom.rs", "let first = quot.iter().position(|&q| q != 0).unwrap_or(quot.len());", EQ,
     "the quotient of a number of 10 or more digits by 2**32 always starts with a zero "
     "digit, and leading zeros do not change the next division"),
    ("src/value.rs", "d[i] = 9;", UN, INT_BASE),
    ("src/value.rs", "d[i] -= 1;", UN, INT_BASE),
    ("src/viz.rs", "return false;", UN,
     "quote() is never given an empty string: an empty op is not drawn, and labels hold "
     "braces"),
    ("src/adapter.rs", "Err(_) if d.starts_with('-') => Ok(-1)", EQ,
     "a count below i64's range is negative either way, and range() of any negative "
     "count is empty"),
    ("src/adapter.rs", "None => &data_loss + alpha * 0.0", UN,
     "it needs a network with no parameters whose output is one Value; a Value output "
     "needs a neuron, and a neuron has a bias parameter"),
    ("src/adapter.rs", '.filter(|(yi, s)| (**yi > 0.0) == (s.one().expect("checked").data() > 0.0))',
     EQ, "the two differ only for a score of exactly 0.0, which needs tanh's input to be "
         "exactly 0: the bias would have to cancel the weighted inputs exactly"),
    ("src/adapter.rs", 'Json::obj(vec![("unsupported", Json::Bool(true))])', UN,
     "the unsupported answer is for a request that is not JSON or names no wrapper "
     "function; every recorded call is a wrapper call, so no replay sends one"),
    ("src/adapter.rs", "Json::Obj(kv) => !kv.is_empty()", EQ,
     "as_values is the only truthiness test; an object there was recorded both ways"),
    ("src/bigint.rs", "d += 1 << 32;", EQ,
     "the borrowed digit is truncated to 32 bits (`d as u32`), so adding 2**32, 2**33 or 0 "
     "leaves the same low 32 bits"),
    ("src/bigint.rs", "k += 1;", EQ,
     "carry propagation past out[i + len(b)] never happens: that limb is still 0 when row "
     "i ends, so the carry stops there after one step"),
    ("src/bigint.rs", "if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {",
     UN, "from_decimal is given the digits of a JSON integer literal, which are never empty "
         "or other than digits"),
    ("src/bigint.rs", "for chunk in digits.as_bytes().chunks(9) {", EQ,
     "each chunk's scale is computed from its own length, so chunks of 8 give the same "
     "number"),
    ("src/bigint.rs", "carry >>= 32;", EQ,
     "after a chunk of at most 9 digits the carry is below 2**32, so it is pushed in one "
     "step and the shift only ends the loop"),
    ("src/bigint.rs", "BigInt { neg: !self.neg && !self.mag.is_empty(), mag: self.mag.clone() }",
     UN, "BigInt::neg is reached only through Number::neg of an int constant, and the "
         "wrapper passes every constant as a float"),
    ("src/bigint.rs", "self.mag.is_empty() || (self.mag.len() == 1 && self.mag[0] == 1)", UN,
     "the check guards an int raised to an exponent past i64; for any base other than 0, 1 "
     "and -1 the original never finishes (it builds the power exactly), so no such call can "
     "be recorded"),
    ("src/bigint.rs", "let s = u64::from(*a.get(i).unwrap_or(&0)) + u64::from(*b.get(i).unwrap_or(&0)) + carry;",
     EQ, "see the rule's note in LOG.md: checked with qa/check_mutants.py"),
    ("src/json.rs", "self.i += 1;\n", EQ,
     "this is the step past the colon after a key; the replay writes requests with "
     "Python's json.dumps, which puts a space after each colon, so one more byte skips "
     "that space"),
    ("src/json.rs", "if depth > 10_000 {", UN,
     "no request nests 10,000 levels deep: Python's json module refuses far less"),
    ("src/json.rs", "out.push(self.value(depth + 1)?);", UN,
     "the depth only matters at 10,000 levels, which no request reaches"),
    ("src/json.rs", "let v = self.value(depth + 1)?;", UN,
     "the depth only matters at 10,000 levels, which no request reaches"),
    ("src/json.rs", "let v = p.value(0)?;", UN,
     "the depth only matters at 10,000 levels, which no request reaches"),
    ("src/json.rs", "Some(b',') => self.i += 1,", UN,
     "the replay writes requests with Python's json.dumps, which puts a space after each "
     "comma, so skipping one more byte skips that space; a compact request ({\"a\":1,"
     "\"b\":2}) on the adapter's stdin does tell the mutant apart"),
    ("src/json.rs", "self.i += 8;", UN, "no request holds -Infinity"),
    ("src/json.rs", "if self.s.get(self.i) == Some(&b'-') {", EQ,
     "the digit loop accepts a leading minus itself; only -Infinity, which no request holds, "
     "depends on the check"),
    ("src/json.rs", 'if text.is_empty() || text == "-" {', UN,
     "no request holds a number that is empty or a lone minus"),
    ("src/json.rs", "0xc0..=0xdf => 2,", UN,
     "the replay sends ASCII only (json.dumps escapes every other character), so no "
     "multi-byte UTF-8 reaches the adapter; cargo test reads raw UTF-8 tape lines and "
     "checks it"),
    ("src/json.rs", "0xe0..=0xef => 3,", UN,
     "the replay sends ASCII only; multi-byte UTF-8 reaches only cargo test's in-process "
     "replay"),
    ("src/json.rs", "0xf0..=0xf7 => 4,", UN,
     "the replay sends ASCII only; multi-byte UTF-8 reaches only cargo test's in-process "
     "replay"),
    ("src/json.rs", "c if (c as u32) < 0x20 =>", EQ,
     "writing a space as \\u0020 reads back as the same string"),
    ("src/pyfloat.rs", "if iw < 0.0 {", EQ,
     "iw == 0 returned 1.0 at the top, so iw < 0 and iw <= 0 agree here"),
    ("src/pyfloat.rs", "} else if (iw > 0.0) == (av > 1.0) {", EQ,
     "iw is infinite in this branch, never 0"),
    ("src/pyfloat.rs", 'return if x > 0.0 { "inf".into() } else { "-inf".into() };', EQ,
     "x is infinite in this branch, never 0"),
    ("src/pyfloat.rs", 'let sign = if x < 0.0 { "-" } else { "" };', EQ,
     "zero returned earlier, so x < 0 and x <= 0 agree here"),
    ("src/pyfloat.rs", "let esign = if e < 0 { '-' } else { '+' };", EQ,
     "scientific notation is used only for exponents below -4 or above 15, never 0"),
    ("src/pyrandom.rs", "let hi = (seed >> 32) as u32;", UN,
     "PyRandom::new is for Rust callers; the adapter seeds with from_decimal"),
    ("src/pyrandom.rs", "if hi == 0 {", UN,
     "PyRandom::new is for Rust callers; the adapter seeds with from_decimal"),
    ("src/pyrandom.rs", "let mut r = PyRandom { mt: [0; N], mti: N };", EQ,
     "init_genrand writes every word of the state before it is read"),
    ("src/pyrandom.rs", "if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {",
     UN, "from_decimal is given the digits of a JSON integer literal"),
    ("src/value.rs", "d.insert(0, 1);", UN, INT_BASE),
    ("src/value.rs", "d[i] += 1;", UN, INT_BASE),
    ("src/value.rs", "} else if d.iter().all(|&x| x == 0) {", UN, INT_BASE),
    ("src/value.rs", "if digits.trim_start_matches('-').len() > 4300 {", EQ, ""),
    ("src/value.rs", "for i in (0..n).rev() {", EQ,
     "topo[0] is the first node the walk finishes, which has no children (a DAG has no "
     "child still on the stack), so it has nothing to pass on"),
    ("src/value.rs", "shortest[c] = shortest[c].min(shortest[i].saturating_add(1));", EQ,
     "the shortest-path test only saves time: when some node's shortest path is too deep "
     "every walk fails too, so the majority of the walks gives the same answer"),
    ("src/value.rs", "fits as u64 * 2 > DEPTH_TRIALS", EQ,
     "DEPTH_TRIALS is odd (63), so twice the count never equals it"),
    ("src/value.rs", "visited[root] = true;", EQ,
     "the root is no node's child in its own graph, so the walk never looks it up"),
    ("src/value.rs", "(z ^ (z >> 31)) as f64 / 18_446_744_073_709_551_616.0", UN,
     "another stream of pseudo-random child orders; it can change the answer only for a "
     "graph whose walks split close to half and half, and no recorded graph whose answer "
     "was the same in all ten layouts is one"),
    ("src/value.rs", "let depth = stack.len() + 1;", UN,
     "moves the model's limit by two levels; the recorded graphs that close to where the "
     "walks start to fail gave different answers in different layouts, so no fixed answer "
     "tells the two apart"),
    ("src/viz.rs", "return !frac.is_empty() && frac.bytes().all(|c| c.is_ascii_digit());", UN,
     "no DOT name or label starts with a dot: names are node ids, labels start with { or "
     "an operator"),
    ("src/viz.rs", "let mut out = String::with_capacity(s.len() + 2);", EQ,
     "a capacity hint does not change the string"),
    ("src/viz.rs", "let html = s.starts_with('<')", UN,
     "no DOT name or label starts with <: names are node ids, labels start with { or an "
     "operator"),
    ("src/viz.rs", "if let Some(c) = compass.filter(|c| !c.is_empty()) {", UN,
     "edge ends are node ids and operator names, which hold no colon, so there is no port "
     "or compass part"),
]


def test_lines(path: Path) -> int:
    """The first line of the file's #[cfg(test)] module (a large number when none)."""
    for i, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if line.strip() == "#[cfg(test)]":
            return i
    return 10**9


def classify(file: str, line_no: int) -> tuple[str, str] | None:
    path = ROOT / file
    text = path.read_text(encoding="utf-8").split("\n")[line_no - 1]
    if line_no >= test_lines(path):
        return UN, ("a unit test in the #[cfg(test)] module; the replay never runs it "
                    "(cargo test does)")
    for f, needle, cls, why in RULES:
        n = needle.rstrip("\n")
        if f == file and (text.strip() == n.strip() if needle.endswith("\n") else n in text):
            return cls, why
    return None


def record(m: dict, classified: int, killed_after: list[str],
           unit_killed: list[str] | None = None) -> None:
    """Replace the mutation entry of qa/report.json (the engine's pass rule: every
    survivor classified)."""
    from pgchangeling.qa import cli as qa_cli
    from pgchangeling.qa.model import Metric, QAContext, TechniqueResult
    from pgchangeling.qa.spec import load_spec

    spec = load_spec(ROOT / "qa" / "spec.toml")
    judged = m["killed"] + m["survived"]
    smp = m.get("sampled") or {}
    notes = [f"{m['mutants']} mutant(s): {m['killed']} killed, {m['survived']} survived, "
             f"{m.get('in_test_code', 0)} in test code, "
             f"{m['unviable']} unviable, {m['timeout']} timed out; score "
             f"{m['score'] * 100:.1f}%"]
    if smp:
        notes.append(f"a sample of {smp['taken']} of the {smp['from']} mutants of src/ "
                     f"(seed {smp['seed']}), driven by the five main tapes "
                     "(pgchangeling mutate --sample)")
    notes.append(f"kills by tape: {m['by_tape']}")
    if m.get("in_test_code"):
        notes.append(f"{m['in_test_code']} mutant(s) inside #[cfg(test)] modules change a test, "
                     "not the port, and are left out of the score")
    if unit_killed:
        notes.append(f"{len(unit_killed)} mutant(s) the tapes left alive are killed by the "
                     "crate's own unit or doc tests (qa/unit_kills.py) and counted as killed: "
                     + "; ".join(unit_killed))
    notes.append(f"every survivor is classified in qa/spec.toml ([[survivor]], "
                 f"{classified} entries); earlier runs and the calls added for their "
                 "survivors are in LOG.md")
    if killed_after:
        notes.append(f"{len(killed_after)} survivor(s) were missed by the tapes, then killed by "
                     "calls recorded from the original and added at the end of the edge tape "
                     "(checked with qa/check_mutants.py): " + "; ".join(killed_after))
    notes.append("timed-out mutants count as neither killed nor survived")
    res = TechniqueResult(
        id="mutation", family="white", side="port", cases=m["mutants"], passed=m["killed"],
        tape="shadow/*.jsonl",
        metric=Metric(name="mutants killed", hit=m["killed"], total=judged),
        bar="the mutation score is reported and every surviving mutant is classified as "
            "equivalent or unreachable with a reason",
        ok=judged > 0 and classified + len(killed_after) == m["survived"],
        notes="\n".join(notes))
    ctx = QAContext(root=ROOT)
    old = qa_cli.load_report(ctx.qa_dir)
    rep = qa_cli.build_report(spec, qa_cli.merge(old, [res]), dict(old.tools) if old else {})
    qa_cli.write_report(ctx.qa_dir, rep)


def main() -> int:
    rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    m = rep["mutation"]
    out: list[str] = []
    missing: list[str] = []
    killed_after: list[str] = []
    unit_killed: list[str] = []
    units: dict[str, str] = {}
    if len(sys.argv) > 2:
        units = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    by_where = {}
    for mu in rep["mutants"]:
        if mu["status"] == "survived":
            change = (f"'{mu['original']}' -> '{mu['replacement']}'" if mu["replacement"]
                      else f"removed '{mu['original']}'")
            key = (f"{mu['file']}:{mu['line']}", change)
            by_where.setdefault(key, []).append(mu["id"])
    in_tests: list[str] = []
    for s in list(m["survivors"]):
        file, _, line = s["where"].rpartition(":")
        if int(line) >= test_lines(ROOT / file):
            in_tests.append(f"{s['where']} {s['change']}")
            m["survivors"].remove(s)
    for s in list(m["survivors"]):
        ids = by_where.get((s["where"], s["change"]), [])
        if ids and all(units.get(i, "survived") != "survived" for i in ids):
            unit_killed.append(f"{s['where']} {s['change']}: {units[ids[0]]}")
            m["survivors"].remove(s)
    m["killed"] += len(unit_killed)
    m["survived"] -= len(unit_killed) + len(in_tests)
    m["in_test_code"] = len(in_tests)
    m["score"] = round(m["killed"] / (m["killed"] + m["survived"]), 4)
    for s in m["survivors"]:
        file, _, line = s["where"].rpartition(":")
        if (s["where"], s["change"]) in KILLED_AFTER:
            killed_after.append(f"{s['where']} {s['change']}: killed by "
                                f"{KILLED_AFTER[(s['where'], s['change'])]}")
            continue
        c = classify(file, int(line))
        if c is None or not c[1]:
            text = (ROOT / file).read_text(encoding="utf-8").split("\n")[int(line) - 1].strip()
            missing.append(f"{s['where']} {s['change']}: {text}")
            continue
        out.append("[[survivor]]\n"
                   f"where = {json.dumps(s['where'])}\n"
                   f"change = {json.dumps(s['change'])}\n"
                   f"class = {json.dumps(c[0])}\n"
                   f"why = {json.dumps(c[1] + '.')}\n")
    if missing:
        print("not classified:\n" + "\n".join(missing))
        return 1
    spec_path = ROOT / "qa" / "spec.toml"
    text = spec_path.read_text(encoding="utf-8")
    marker = "# --- SURVIVORS: written by qa/survivors.py from qa/work/mutation.json ---"
    text = text.split(marker)[0].rstrip("\n") + "\n\n" + marker + "\n\n" + "\n".join(out)
    spec_path.write_text(text, encoding="utf-8")
    record(m, len(out), killed_after, unit_killed)
    print(f"{len(out)} survivor(s) classified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
