# LOG

Each iteration of the replay loop, in order: what was recorded, what differed, what
changed. Numbers are the ones measured at the time.

## 1. The wrapper, and a first look at the original

micrograd's API is a graph of objects, so `fuzz/micrograd_calls.py` turns JSON into calls
(an expression as leaves and ops, a network by its seed) and the results back into JSON.
Recording the same 2,000 random calls twice gave 81 lines that differ byte for byte and
none beyond the replay tolerance: `Value._prev` is a `set`, ordered by memory address, and
`backward()` sums gradients in that order.

Under the recorder, `backward()` on a chain of 994 nodes works and on 995 raises
`RecursionError` (Python's limit of 1,000 frames, less the frames above it). The port
walks the graph without recursion; its adapter applies that depth (`PYTHON_TOPO_DEPTH`).

## 2. A draft random tape (2,000 calls, seed 1): 1,998 of 2,000

- **`draw`: `-0.0000` where Python writes `0.0000`.** `relu()` of a negative number
  returns the int `0`, and `-v` multiplies by the int `-1`; int times int stays the int
  `0`, which has no sign. The port's data became a `Number`: a float, or a Python int of
  any size (`src/bigint.rs`), with Python's mixed arithmetic. From `0**0` (the int 1) the
  ints grow exactly past the float range, which the edge tape now checks.
- **`OverflowError` where the port said `ComplexValue`.** `(-1e300) ** 2.739` is a complex
  power in Python whose size overflows, so Python raises `OverflowError`. The port now
  checks the size before calling it complex.

After both: 2,000 of 2,000.

## 3. The suite tape: 232 of 232

coverage showed `__repr__` never ran, so `expr` returns `repr()` of the root as well.

## 4. The edge tape: 1,010 of 1,011

A DOT label with a newline: the adapter split the DOT text into lines, Python keeps one
entry per statement. `draw_dot_body` now returns the statements. 1,011 of 1,011.

## 5. The random tape (10,000, seed 20261203): 9,998 of 10,000

- **`repr()` of 642427059382234.25.** Two shortest strings read back as this float; Rust's
  `{:e}` rounds the tie up (`.3`), Python's repr to even (`.2`). `pyfloat::repr` now takes
  the shortest length and rounds to it exactly, half to even.
- **A gradient off by 0.3%.** Recorded again in 60 processes with other objects allocated
  first, Python itself gave two answers for this call: `-5963037226620.0205` and
  `-5946654437549.07` (the port's, bit for bit). Every tape was then recorded under eight
  more layouts (`record.py --pad N`), and the calls whose answers differ beyond the
  tolerance (2 random, then 3 holdout) moved to `shadow/layouts/`, each with every answer
  the original gave (`fuzz/layouts.py`).

Replaying the edge tape took 13 s in process: the JSON reader checked the whole rest of
the line as UTF-8 for every character of a string, which is quadratic on the 100,000-op
chain. It now checks one character at a time: 127 ms.

## 6. The holdout tape (20,000, seed 7): 19,997 of 19,997 on its first replay

Plus its 3 layout-dependent calls. Nothing changed.

## 7. Release testing (qa/spec.toml)

The engine's generic guesses include counts like `backward=2**63` and
`MLP(2**63, ...)`, on which the original runs until memory runs out, so no answer could be
recorded. The wrapper now refuses a count or size above 1,000,000 with `ValueError`
(both sides); no recorded call has one that large. One decision-table rule was wrong (an
input of 400 does not always overflow: it depends on the sign of the weight); the rule
was replaced. All ten black-box and pattern techniques then matched.

The security probe gave `MLP` a list of 3,000,000 layer sizes; Python built it in 4.4 GB.
The wrapper now also refuses a network of more than 1,000,000 layers or parameters.
The replay waits 30 s for one answer, and `demo.ipynb`'s 100 training steps take the
original about 40 s, so that call moved to `shadow/long/demo.jsonl` and the suite keeps
the first 20 steps.

The white-box replay first reproduced 4 fewer calls than were recorded: the chains at
the recursion limit, run from a deeper stack. The replay now gives the wrapper the same
room below Python's limit of 1,000 frames as the recorder did.

## 8. Mutation testing

`pgchangeling mutate`, a sample of 300 of the port's mutants (seed 1), the four main
tapes:

| Run | Mutants in `src/` | Killed | Survived | Unviable | Timed out | Score |
|---|---|---|---|---|---|---|
| 1, edge tape of 1,011 calls | 780 | 203 | 83 | 5 | 9 | 71.0% |
| 2, edge tape of 1,029 calls | 783 | 212 | 79 | 3 | 6 | 72.9% |
| 3, edge tape of 1,037 calls | 783 | 216 | 75 | 3 | 6 | 74.2% |
| 4, final source, edge tape of 1,037 calls | 796 | 203 | 89 | 2 | 6 | 69.5% |

Run 1 was on the source before the count limit. After it, 18 calls aimed at the
survivors were recorded from the original and added at the end of the edge tape (int
carries and borrows, the parity of huge exponents, an int of 4,300 digits, truthiness of
objects, a target of 0, an astral-plane label). After run 2, 8 more (a shorter operand on
the left, a zero limb, long carries, a label whose surrogate pair has a high half above
U+D800). The network limit then added code, so run 4 sampled a different set; 5 of its
survivors were the limit's own edges, killed by 5 calls added after it (checked with
`qa/check_mutants.py`). The other 84 are classified in `qa/spec.toml`: 41 in unit tests,
17 not reachable by a replay, 26 equivalent.

## 9. The matrix again, after a restart (2026-12-04)

A machine restart interrupted the release test matrix after `qa/run.sh` was last edited, so
the whole script ran again on unchanged source and tapes, in 28 minutes: all 24 techniques
pass. Mutation (run 5, same sample, seed 1, edge tape of 1,042 calls): 206 killed, 83
survived, 5 unviable, 6 timed out, 71.3%. The 5 survivors of run 4 that the added calls
kill are now killed by the replay itself, and one survivor that run 4 classified as
equivalent (`src/adapter.rs:453`, `>` to `>=`) did not survive, so 83 are classified: 41 in
unit tests, 17 not reachable by a replay, 25 equivalent. The security probe's large inputs
took 2 to 6 s each instead of under 1 s, with the same peak memory; other runs shared
the machine.

## 10. 0.1.1: the recursion limit and the mutation labels (2026-12-10)

An independent audit replayed 19,558 new calls recorded on Python 3.11.4 and found one
real difference and two wrong survivor labels (PGoblin's docs/CHANGELING-RELIABILITY.md).

**Recursion limit.** On a 994-op chain with 167 `sub(i, 0)` nodes the original returns a
result in every layout tried and 0.1.0 raised `RecursionError`. Two things were wrong:

- The depth rule. On 3.11 a `build_topo` call that finds its node unvisited also calls
  `set.add`, a C call that takes one level of the same budget; a call that finds its node
  visited does not. Measured on 3.11.4 with a chain whose leaf is also a direct child of
  the root: the walk fits one more level when the leaf is visited first. So a first visit
  may be call 994 and a revisit call 995; 0.1.0 allowed 994 for both.
- The child order. Python walks a node's two children in set order, which follows memory
  addresses; 0.1.0 always took operands in order, so it went down the long chain first
  and reached the leaf there. Python reaches it early through one of the `sub` nodes.

Python's order is not uniform: on 3.11.4 consecutive values sit 128 bytes apart, so two
children usually share a hash slot and the second one's place depends on higher address
bits. Modelling the allocator was not attempted. Instead the port now decides by walks:
if some node's shortest path is too deep it fails; otherwise it takes the answer most of
63 seeded walks give, each walking a node's operands in order with chance 0.7. The chance
was chosen by measurement. Graphs at the limit (`fuzz/gen_depth.py`) were recorded under
ten layouts (`record.py --pad`); against the graphs whose answer was the same in all ten,
uniform order (0.5) missed 6 of 795 and 9 of a further 112, operand order always (1.0,
close to the 0.1.0 rule) 46 and 41, and 0.7 missed 3 and 2. On `add(i, i - 1)` chains
the original fails from 1,325 ops in every layout, while uniform order would have
passed them up to 1,475.

These graphs, 668 in all with the audit's three, are the new tape `shadow/depth.jsonl`
(566 calls), `shadow/layouts/depth.jsonl` (100 whose answer changed between layouts) and
`shadow/known/depth.jsonl`: 2 graphs (add and mul chains with skips of 2, about 1,550
ops) where the original raised `RecursionError` in all ten layouts and the port returns a
result. 0.1.0 matched 317 of the first 345 consistent calls of the depth tape.

After the choice, 350 new graphs (chains seed 31337, mix seed 777001) were recorded under
ten other layouts: 0.1.1 matched 321 of the 322 whose answer was the same in all ten and
gave one of the original's answers on the 28 others; 0.1.0 matched 261 of the 322. The
one miss is an add/mul chain with skips where the original returned a result in every
layout and the port raises `RecursionError`.

The audit's four tapes on 0.1.1: 19,555 of 19,558 (a311 11,600 of 11,600, b311 3,900,
c311 3,497 of 3,500, n311 558). The 3 in c311 are the layout-dependent gradient sums the
audit found: the original itself gives several answers there, and the port's answer was
seen from the original under other layouts. On the audit's 3.12.3 and 3.14.7 tapes 11,595
of 11,600 match: 4 graphs return a result on those versions and fail on 3.11 and in the
port, and one gradient is layout-dependent.

Speed: the depth check runs only when a graph's longest path is past the limit (each node
keeps its height), so ordinary graphs pay one comparison. The README's benchmark was
measured on 0.1.0 and not run again.

**Mutation labels.** The audit refuted 2 of 10 sampled equivalent claims: `src/value.rs:95`
(`1` to `0`) fails the crate's unit test `minus_one_is_exact`, and `src/json.rs:131` (`1`
to `2`) is reachable by a compact request, so not equivalent. Survivors had been judged
by the tapes alone and the unit tests never run on them. Now `qa/unit_kills.py` runs
`cargo test --lib` and `cargo test --doc` on every survivor; one that fails counts as
killed, and a mutant inside a `#[cfg(test)]` module is left out of the score. The rules
in `qa/survivors.py` for the exact int exponent minus one now say unreachable, not
equivalent: an int base shows them, and the wrapper never builds one with a working
backward.

Run 5 recounted: of its 83 survivors, 41 were in test code and 8 more fail the unit tests
(both refuted ones among them), leaving 34: 214 killed of 248, 86.3%, not 71.3%. Run 6 on
the 0.1.1 source with the depth tape added as a fifth tape: 300 of 849 mutants (seed 1),
202 killed by the tapes, 9 by the unit tests (including `value.rs:95` and `json.rs:131`
again), 37 in test code, 42 survived (27 equivalent, 15 unreachable), 3 unviable, 7 timed
out: 211 of 253, 83.4%. The other release-testing techniques were not run again for 0.1.1;
their rows in `qa/REPORT.md` are from 2026-12-04.

`./verify.sh --full` on 0.1.1 (Python 3.11.4 in a fresh environment): the suite (232),
random (10,000), edge (1,042) and holdout (20,000) recordings answer as the tapes say.
The script had passed one path to `fuzz/gen_suite.py`, which takes two (the suite plan and
the long plan), and stopped there; it now passes both. The depth plan recorded with the
coverage probe on failed 9 graphs that succeed without it: the probe takes stack depth,
so `fuzz/record.py`'s note that the tape is the same either way does not hold at the
limit, and the depth tape is now recorded without it. Recorded so, 662 of its 666 calls
answered as the tape says; the other 4 had answered alike under the ten layouts of the
tape and answered the other way under this one, so `--full` reports that comparison
rather than requiring it.
