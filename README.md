# pgchangeling-micrograd

A Rust port of [micrograd by Pushkal Gupta](https://github.com/Pushkal-Gupta/micrograd)
(commit `a0e1b7a`): a scalar autograd engine (`Value`) and a small neural network library
(`Neuron`, `Layer`, `MLP`), plus the graph drawing helper (`draw_dot`). It is proved by
replaying 31,941 calls recorded from the Python original on Python 3.11.4, the reference
it follows (Unicode 14.0.0); all 31,941 match, 105 of them by matching one of the answers
the original gives under different memory layouts (see below). 2 more graphs at the
recursion limit are known to differ; they are kept apart in `shadow/known/` and never
count as matched (below). Release testing (24 techniques) is in [`qa/REPORT.md`](https://github.com/Pushkal-Gupta/pgchangeling-micrograd-rs/blob/main/qa/REPORT.md). The crate has no dependencies.

It is a worked example of PGchangeling, the replay check in PGoblin
([pgremlin.com](https://pgremlin.com)): record what the old code really did, replay it on
the new code, fix the biggest group of differences, repeat. The replay tool is
[pgchangeling](https://github.com/Pushkal-Gupta/pgchangeling). The Python original is
also packaged on its own as [pgmicrograd](https://github.com/Pushkal-Gupta/pgmicrograd).

## Use it

Built and tested with Rust 1.99.0; it declares Rust 1.80 as the oldest it needs, untested
there.

```sh
cargo add pgchangeling-micrograd
```

```rust
use pgchangeling_micrograd::{Input, PyRandom, Value, MLP};

// The notebook's neuron: o = tanh(x1*w1 + x2*w2 + b), every gradient by backward().
let (x1, x2) = (Value::new(2.0), Value::new(0.0));
let (w1, w2) = (Value::new(-3.0), Value::new(1.0));
let b = Value::new(6.881_373_587_019_543);
let o = (&(&(&x1 * &w1) + &(&x2 * &w2)) + &b).tanh();
o.backward();
assert!((o.data() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
assert!((x1.grad() + 1.5).abs() < 1e-12 && (w1.grad() - 1.0).abs() < 1e-12);

// MLP(3, [4, 4, 1]) after random.seed(1337): the same weights as Python's, trained for
// 50 steps of 0.05 as in micrograd_advanced.ipynb.
let mut rng = PyRandom::new(1337);
let model = MLP::new(3, &[4, 4, 1], &mut rng);
let xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, -1.0, -1.0]];
let ys = [1.0, -1.0, -1.0, 1.0];
let mut loss = Value::new(0.0);
for _ in 0..50 {
    let mut total = Value::new(0.0);
    for (x, y) in xs.iter().zip(ys) {
        let x: Vec<Input> = x.iter().map(|v| Input::Num(*v)).collect();
        let out = model.call(&x).unwrap().one().unwrap().clone();
        total = &total + &(&out - y).pow(2);
    }
    loss = total;
    model.zero_grad();
    loss.backward();
    for p in model.parameters() {
        p.set_data(p.data() + -0.05 * p.grad());
    }
}
assert_eq!(model.parameters().len(), 41);
assert!((loss.data() - 0.012_770_015_590_446_049).abs() < 1e-9);

// Python's own rules: relu of a negative is the int 0; tanh overflows past 354.89.
assert_eq!(format!("{:?}", Value::new(-2.0).relu()), "Value(data = 0)");
assert!(Value::new(355.0).try_tanh().is_err());
```

`cargo test` compiles and runs this block (the README is the crate's doc page).

| Python | Rust |
|---|---|
| `Value(x)`, `Value(x, label=...)` | `Value::new(x)`, `Value::with_label(x, ...)`, `Value::from_number(n)` |
| `v.data`, `v.grad`, `v.label`, `v._op`, `v._prev` | `data()` (or `number()`, exact), `grad()`, `label()`, `op()`, `children()` |
| `a + b`, `a - b`, `a * b`, `a / b`, `-a`, with a number on either side | the operators on `&Value`, `Value` and `f64`, which panic where Python raises; `try_add`, `try_sub`, `try_mul`, `try_div`, `try_neg`, `try_radd`, `try_rsub`, `try_rmul`, `try_rdiv` return the error |
| `a ** e` (an `int` or `float`) | `pow(e)`, `try_pow(e)` with `Exponent::Int`, `BigInt` or `Float` |
| `tanh()`, `relu()`, `exp()` | `tanh()`/`try_tanh()`, `relu()`, `exp()`/`try_exp()` |
| `backward()` | `backward()`, `try_backward()`; `try_backward_limited(Some(n))` adds Python's recursion limit |
| `random.seed(n)`, `random.uniform(a, b)` | `PyRandom::new(n)`, `PyRandom::from_decimal("n")`, `uniform(a, b)` |
| `Neuron(nin)`, `Layer(nin, nout)`, `MLP(nin, nouts)` | `Neuron::new`, `Layer::new`, `MLP::new`, each taking the `PyRandom` |
| `n(x)`, `parameters()`, `zero_grad()` | `call(&x)`, `parameters()`, `zero_grad()` |
| `repr(v)` | `format!("{v:?}")`, `python_repr()` |
| `trace(root)`, `draw_dot(root).source` | `trace(&root)`, `draw_dot(&root)` (DOT text as graphviz 0.21 writes it) |

A node's data is a `Number`: a float, or an int of any size where Python's arithmetic
makes one (see below).

## Proof

A tape is a file of calls recorded from the original Python code while it ran: each line
holds one call with its arguments and either its result or the name of the exception it
raised. micrograd works with a graph of objects, so the calls go through
`fuzz/micrograd_calls.py`, six functions that build the graph from JSON, run the original
and return what it computed as JSON:

- `expr(leaves, ops, backward=1, root=-1)`: one leaf `Value` per number, one node per op
  (`["mul", 0, 1]`, `["pow", 3, 0.5]`, `["rsub_c", 2.0, 4]`...), then `backward()` on
  `nodes[root]` that many times; returns every node's data, grad, `_op` and `len(_prev)`,
  and `repr()` of the root.
- `neuron`, `layer`, `mlp_forward(seed, nin, nouts, x, params=None, backward=False)`:
  `random.seed(seed)`, the network, a forward pass, and the gradients.
- `mlp_train(seed, nin, nouts, xs, ys, steps, lr, loss, zero_grad, alpha)`: the training
  loops of `micrograd_advanced.ipynb` (squared error) and `demo.ipynb` (max-margin loss with
  L2 and the learning-rate schedule); returns each step's loss and the final parameters.
- `draw(leaves, ops, ..., labels)`: `draw_dot()`'s DOT text, with node ids replaced.

The wrapper's own rules (a number is a JSON number or `"inf"`, `"-inf"`, `"nan"`; a
complex result raises `ComplexValue`) are written at the top of the file; the port's
adapter follows them. Everything below is recorded in
[`shadow/verification.json`](https://github.com/Pushkal-Gupta/pgchangeling-micrograd-rs/blob/main/shadow/verification.json), and one command checks it:

```sh
./verify.sh
```

It runs `cargo test`, which runs the unit tests, the README's example and every tape in
process, and checks each tape's SHA-256 and call count. `./verify.sh --full` also records
the tapes again from the original in a fresh environment and requires every call to match
the tape in `shadow/` within the tolerance below (not byte for byte; see "Answers that
depend on memory layout"). For the depth tape it reports the calls that answer otherwise
instead of failing: near the recursion limit a new layout can change the original's answer
(on the last run, 4 of 666).

### Tapes

Recorded from micrograd at `a0e1b7a` on Python 3.11.4 (graphviz 0.21 for the drawing
calls). Replayed with `cargo test`:

| Tape | Calls | Where the calls came from | Match |
|---|---|---|---|
| `shadow/suite.jsonl` | 232 | the notebooks and READMEs turned into calls (`fuzz/gen_suite.py`): `f(x) = 3x**2 - 4x + 5`, `L = (a*b + c) * f` and its nudges, the neuron with `tanh` and with `tanh` written through `exp`, `a + a`, the intermediate notebook's `Neuron`, `Layer` and `MLP` and its steps without zeroing the gradients, the advanced notebook's 50 steps, the drawing examples, and the first 20 training steps of `demo.ipynb` on its own `make_moons` data | 232 of 232 |
| `shadow/long/demo.jsonl` | 1 | `demo.ipynb`'s full 100 training steps, kept apart because the original takes about 40 s for it and a replay waits 30 s for one answer | 1 of 1 |
| `shadow/random.jsonl` | 9,998 | `fuzz/gen_random.py`, seed 20261203: graphs of 1 to 60 ops over leaves at several scales, reused nodes, every op, odd exponents; networks, training and drawings of random shapes | 9,998 of 9,998 |
| `shadow/edge.jsonl` | 1,042 | `fuzz/edge_cases.py`: `tanh` and `exp` around overflow, powers of negative and zero bases with every kind of exponent, division by zero and by tiny numbers, `relu` at zero and the ints it makes, reused nodes and repeated `backward()`, chains on both sides of the recursion limit (up to 100,000 nodes), malformed arguments, odd network shapes and seeds, training corner cases, DOT labels that need quoting, the wrapper's own limits; the last 31 calls were added after the mutation runs | 1,042 of 1,042 |
| `shadow/holdout.jsonl` | 19,997 | the random generator, seed 7, recorded after the port matched the others and never used to change it | 19,997 of 19,997, on its first replay |
| `shadow/depth.jsonl` | 566 | graphs at the recursion limit (`fuzz/gen_depth.py`): 3 from an independent audit (2026-12-10) that version 0.1.0 got wrong, then 400 chains of 988 to 1,000 ops with a few `sub(i, 0)` nodes or skip adds (seed 99173), 25 `add(i, i - 1)` chains of 1,200 to 1,800 ops, and 240 add or mul chains with skips (seed 60601); each recorded under ten layouts, the 100 whose answer changed between layouts are in `shadow/layouts/depth.jsonl`, and 2 the port gets wrong are in `shadow/known/depth.jsonl` | 566 of 566 |
| `shadow/layouts/*.jsonl` | 105 | calls whose answer depends on memory layout (below) | 105 of 105 |

The original raised an exception on 0 suite calls, 2,738 random calls, 362 edge calls
and 5,371 holdout calls; those count only when the port raises the same exception type.
The release-testing tapes in `shadow/qa/` (generated from `qa/spec.toml`: equivalence
classes, boundaries, a decision table, state machines, use cases, error guesses, pairwise
and orthogonal arrays, fuzzing and defect patterns) are replayed by `cargo test` too; see
[`qa/REPORT.md`](https://github.com/Pushkal-Gupta/pgchangeling-micrograd-rs/blob/main/qa/REPORT.md).

### Comparison rules

- Two integers compare exactly; any other two numbers within a relative tolerance of
  1e-9 or an absolute one of 1e-12 (`math.isclose`), the tolerance `pgchangeling replay`
  uses. Strings and booleans compare exactly, lists in order, objects as maps.
- A float that is infinite or NaN is written as the string `"inf"`, `"-inf"` or `"nan"`.
- Exceptions match by type name (`ZeroDivisionError`, `OverflowError`, `TypeError`,
  `ValueError`, `IndexError`, `AttributeError`, `AssertionError`, `RecursionError`, and
  the wrapper's `ComplexValue`), not by message.

### Answers that depend on memory layout

A node keeps its inputs in a `set`, and Python orders a set of objects by their memory
addresses; `backward()` sums each gradient in that order. Floating-point addition is not
associative, so the last bits of a gradient change from run to run: recording the same
2,000 random calls twice gave 81 lines that differ byte for byte, none beyond the
tolerance. In a few ill-conditioned graphs the difference is larger. The first four tapes were
recorded again under eight other layouts (`fuzz/record.py --pad N` allocates N values
first); 5 calls (2 random, 3 holdout) gave answers that differ beyond the tolerance. For
one of them Python gives a gradient of `-5963037226620.0205` in one layout and
`-5946654437549.07` in another, and the port gives the second, bit for bit. These calls are
in `shadow/layouts/` with every answer the original gave, and a port's answer matches when
it is one of them (`fuzz/layouts.py`). The port sums in operand order, one of the orders
Python can take.

The depth tape adds 100 graphs, recorded under ten layouts, that return a result in some
layouts and raise `RecursionError` in others (see "Python behaviour the port keeps", on
`backward()`).

### Coverage of the original

coverage.py 7.18.0 in branch mode over `Code/valueClass.py`, `Code/neuralNet.py` and
`Visualize/visualizeGraph.py`, inside recorded calls and while they are imported:

| Tape | Lines | Branches |
|---|---|---|
| suite | 145 of 147 | 24 of 24 |
| random | 147 of 147 | 24 of 24 |
| edge | 146 of 147 | 24 of 24 |
| holdout | 147 of 147 | 24 of 24 |
| long (one call) | 109 of 147 | 14 of 24 |

Branches run: 24 of 24 in the measured modules of the original, 24 of 24 in ported code.
Nothing in the measured modules is declared not ported, so the two figures are the same.

The suite never calls `c - v` (`__rsub__`) or `c / v` (`__rtruediv__`); the edge tape never
calls `c - v`. Path, condition, MC/DC, loop and data-flow coverage of the original, and
the port's own coverage, are in `qa/REPORT.md`.

### Mutation testing

`pgchangeling mutate` changed the port's source one place at a time, rebuilt the adapter
and replayed the main tapes; a mutant is killed when a call that matched now differs.
Each run took a sample of 300 mutants (seed 1); the source grew between runs, so each
sample is drawn from a slightly different set (LOG.md has every run):

| Run | Mutants in `src/` | Killed | Survived | Unviable | Timed out | Score |
|---|---|---|---|---|---|---|
| 1, edge tape of 1,011 calls | 780 | 203 | 83 | 5 | 9 | 71.0% |
| 2, edge tape of 1,029 calls | 783 | 212 | 79 | 3 | 6 | 72.9% |
| 3, edge tape of 1,037 calls | 783 | 216 | 75 | 3 | 6 | 74.2% |
| 4, 0.1.0 source, edge tape of 1,037 calls | 796 | 203 | 89 | 2 | 6 | 69.5% |
| 5, 0.1.0 source, edge tape of 1,042 calls | 796 | 206 | 83 | 5 | 6 | 71.3% |
| 5 recounted (below) | 796 | 214 | 34 | 5 | 6 | 86.3% |
| 6, 0.1.1 source, the depth tape added | 849 | 211 | 42 | 3 | 7 | 83.4% |

Runs 1 to 5 counted a mutant inside a `#[cfg(test)]` module as a survivor, and judged
survivors by the tapes alone. An independent audit (2026-12-10) showed two survivors of
run 5 classed equivalent were not: `src/value.rs:95` (`1` to `0` in the exact int
exponent minus one) fails the crate's own unit test `minus_one_is_exact`, and
`src/json.rs:131` (`1` to `2` after a comma) fails a unit test too and is out of the
replay's reach, not equivalent. Since then every survivor is run against `cargo test
--lib` and `cargo test --doc` (`qa/unit_kills.py`); one they fail counts as killed, and a
mutant inside a test module is left out of the score (it changes a test, not the port).
Recounted this way, run 5 has 41 mutants in test code, 8 more killed by the unit tests
(both of the above among them), and 34 survivors. Run 6 (`qa/spec.toml`, `[[survivor]]`,
written by `qa/survivors.py`): 202 killed by the tapes and 9 by the unit tests, 37 in test
code, and 42 survivors:

- **Not reachable by a replay (15).** Code for Rust callers (`PyRandom::new`), the
  adapter's `unsupported` answer, JSON the replay never sends (multi-byte UTF-8, nesting
  10,000 deep, an empty number or integer literal), DOT names that never start with `<` or `.`, a positive int's `relu` gradient, which
  always sits behind a `0**0` whose own gradient raises, the exact int exponent minus one,
  which only an int base can show (`Value(-1) ** (2**64 + 1)`), and two changes to the
  recursion-limit model that move only answers the original itself gives differently in
  different layouts.
- **Equivalent (27).** Bounds already excluded by an earlier branch, capacity hints, a
  carry that cannot propagate, digits truncated to 32 bits anyway, and in the
  recursion-limit model an odd number of trials, a shortcut that only saves time and a
  root that is never revisited.

### Release testing

`qa/spec.toml` describes the six wrapper functions for the pgchangeling qa engine, which
generates cases for each technique, records them on the original and replays them on the
port; `qa/REPORT.md` has every result and `pgchangeling qa check` gates on it. All 24
techniques pass. The white-box measures on the original are over the 28 functions and
methods of the three files (`qa/white_original.py` runs the engine's white-box runner
with a replay through the wrappers): 110 of 110 lines and 24 of 24 branches, 32 of 36
basis paths (the 4 left are infeasible, each with its reason), 12 of 12 condition
outcomes, every condition combination, 6 of 6 conditions with a unique-cause MC/DC pair,
25 of 28 loop iteration classes (3 infeasible), 116 of 116 def-use pairs. The nested
`_backward` closures, `build_topo` and `build` are measured with `sys.monitoring`
(`qa/white/nested.json`). On the port, `cargo test` with LLVM's coverage
(`qa/port_coverage.sh`) runs 1,668 of 1,807 lines and 309 of 360 branches; the lines it
leaves are listed in `qa/white/statement.json`. `cargo clippy --all-targets -- -D warnings
-W clippy::pedantic` reports nothing; the lints allowed are listed with their reasons at
the top of `src/lib.rs`. The packaged crate (`cargo package`), unpacked and built on its
own, answers every tape and passes its doctest; a 10 MB input to every parameter is
answered within the time and memory limits.

| Technique | Cases | Result | Measure |
|---|---:|---|---|
| Equivalence partitioning (`ep`) | 138 | pass | cases matching the original: 138 of 138 |
| Boundary values (`bva`) | 109 | pass | cases matching the original: 109 of 109 |
| Decision table (`decision`) | 14 | pass | cases matching the original: 14 of 14 |
| State transitions (`state`) | 19 | pass | transitions exercised: 7 of 7 |
| Use cases (`usecase`) | 9 | pass | cases matching the original: 9 of 9 |
| Error guessing (`errorguess`) | 181 | pass | cases matching the original: 181 of 181 |
| Pairwise (`pairwise`) | 151 | pass | value pairs covered by the rows: 922 of 922 |
| Fuzzing (`fuzz`) | 1,200 | pass | cases matching the original: 1,200 of 1,200 |
| Statement coverage (`statement`) | 33,354 | pass | lines of the ported functions run on the original: 110 of 110 |
| Branch coverage (`branch`) | 33,354 | pass | branches of the ported functions taken on the original: 24 of 24 |
| Basis paths (`path`) | 33,354 | pass | basis paths taken (V = cyclomatic complexity per function): 32 of 36 |
| Condition coverage (`condition`) | 33,354 | pass | condition outcomes seen (each atomic condition true and false): 12 of 12 |
| Multiple condition (`mcc`) | 33,354 | pass | condition combinations seen (short-circuit vectors, decisions with at most 4 conditions): 12 of 12 |
| MC/DC (`mcdc`) | 33,354 | pass | conditions shown to independently affect their decision: 6 of 6 |
| Loop testing (`loop`) | 33,354 | pass | loop iteration classes reached (0, 1, 2, many): 25 of 28 |
| Data flow (all-uses) (`dataflow`) | 33,354 | pass | def-use pairs exercised (all-uses: c-uses, and p-uses per branch): 116 of 116 |
| Mutation (`mutation`), a sample of 300 of the 849 mutants (seed 1) | 300 | pass | mutants killed: 211 of 253 |
| Static analysis (`static`) | 1 | pass | open findings (of all findings): 0 of 0 |
| Risk matrix (`matrix`) | 6 | pass | functions at the depth their risk requires: 6 of 6 |
| Targeted regression (`regression`) | 33,349 | pass | calls matching on every tape: 33,349 of 33,349 |
| Defect patterns (`pattern`) | 178 | pass | cases matching the original: 178 of 178 |
| Orthogonal arrays (`oat`) | 81 | pass | cases matching the original: 81 of 81 |
| Installed artifact (`artifact`) | 33,350 | pass | tape calls and examples passing on the installed artifact: 33,350 of 33,350 |
| Security (`security`) | 37 | pass | security checks passed: 3 of 3 |

Verdict: pass (2026-12-03).

### Fresh inputs and the release gate

API coverage: 28 of 28 public callables of the original ported, 0 called by name on a tape

None is called by name because every tape calls the six wrappers in
`fuzz/micrograd_calls.py`, which reach all 28 (`shadow/api.json`).

`pgchangeling release-check` gates a release on five stages: the manifest, the
fresh-input stage, a blind review of every mutation survivor, the API report and a check
of this README. The fresh-input stage runs on Python 3.11.4 from this port's own spec,
`qa/fresh_spec.py`: random calls of every wrapper from a seed chosen at run time, written
from micrograd's documentation, plus the shared probes.

```sh
MICROGRAD_SRC=/path/to/micrograd pgchangeling fresh qa/fresh_spec.py \
    --out shadow/fresh.json -- target/release/pgchangeling-adapter
```

The stage records each call from the original through the Recorder, as every tape was, and
one frame below a script's top level (`CALLER_FRAMES = 1`), because `fuzz/record.py` calls
each wrapper from its `main()`. Near the recursion limit that frame decides the answer. With
no explanation file, the stage agreed on 12,827 of 12,827 calls at each of three seeds on
2026-12-10, among them 142087905046488, which had left 6 calls near the limit when the
stage called each wrapper directly.
`./verify.sh --full` runs the stage too.

The blind review (`shadow/review.json`) rebuilt each of the 42 survivors of run 6: no
probe, spelling or unit test told any of them apart, and every reason in `qa/spec.toml`
agrees. The 2 known differences are listed under `divergences` in
`shadow/verification.json` with their hash, not among the tapes, so they never count as
matched; `cargo test` fails if one of them starts to match.

### Python behaviour the port keeps

These are what the original does; the port does the same, and the tapes check each one.

- `relu()` of a negative number returns the int `0`, and `-v` multiplies by the int
  `-1`, so int arithmetic stays exact: `-relu(x)` is `0`, not `-0.0`, `0**0` is the int
  `1`, and its powers grow past the float range without overflow. The port's `Number`
  carries Python's ints of any size.
- `tanh()` is `(exp(2x) - 1) / (exp(2x) + 1)`: it raises `OverflowError` for x above about
  354.89 and gives NaN for an infinite x.
- Powers follow CPython's `float_pow` (zero to a negative power raises
  `ZeroDivisionError`, an overflow raises `OverflowError`). A negative number to a
  fractional power is a complex number in Python; the port has no complex numbers and
  returns `Error::Complex` (the wrapper raises `ComplexValue` at that op), except that
  Python raises `OverflowError` when the complex result's size overflows, and so does the
  port.
- `repr()` of a float: the shortest digits that read back, ties to even
  (`642427059382234.25` prints as `642427059382234.2`; Rust's own `{}` gives `.3`).
- `backward()` recurses in Python. Under the recorder (Python 3.11.4) a call that first
  visits its node may be 994 levels deep, and a call that finds its node already visited
  995: on 3.11 the first visit also calls `set.add`, a C call that takes one level of the
  same budget. Which call reaches a node first follows the order of each node's two
  children in a set, that is, their memory addresses, so near the limit the original's
  own answer can change from run to run. The port walks the graph without recursion, so
  `backward()` works at any depth; `try_backward_limited(Some(PYTHON_TOPO_DEPTH))` fails
  with `Recursion` where Python does, by a model: never when the longest path fits,
  always when some node's shortest path does not, and otherwise as most of 63 seeded
  walks say, each taking a node's operands in order with chance 0.7. That chance was
  measured, not derived: of the orders tried (0.5 to 1.0) it agreed best with the
  original on graphs recorded under ten layouts. On 350 new graphs at the limit recorded
  afterwards under ten other layouts (LOG.md, section 10), it gave the original's answer
  on 321 of the 322 whose answer was the same in all ten layouts (0.1.0: 261) and one of
  the original's answers on all 28 others. Version 0.1.0
  always took operands in order and missed graphs where Python reaches a node early
  through a short path. Two graphs of the depth tape, `add` and `mul` chains with skips
  of 2 and about 1,550 ops, raise `RecursionError` in all ten layouts and return a
  result in the port (`shadow/known/depth.jsonl`). The calibration is to 3.11.4: Python
  3.12 and 3.14 count recursion differently and return a result on 4 graphs of an audit
  tape where the port (and 3.11) fail.
- The weights are Python's: `PyRandom` is the Mersenne Twister seeded as `random.seed(n)`
  seeds it, and `uniform(-1, 1)` is `-1 + 2 * random()`.

## Speed

Best of five runs on one Apple M5 Max under macOS while other jobs were running, the
workloads in `bench/` on Python 3.14.7 with the original and on this port (Rust 1.99.0),
in process. Both sides print the same checksum (the demo's last digit differs: the
summation order above).

| Workload | Python | Rust |
|---|---|---|
| `demo.ipynb`: MLP(2, [16, 16, 1]), 10 steps of the max-margin loss on 100 points | 4,156.8 ms | 142.1 ms |
| `micrograd_advanced.ipynb`: MLP(3, [4, 4, 1]), 50 steps on 4 points | 28.6 ms | 3.3 ms |
| 10,000 `Neuron(3)` forward and backward passes | 152.6 ms | 21.3 ms |

To reproduce: `MICROGRAD_SRC=<checkout> python bench/bench.py` and
`cargo run --release --example bench`.

## Anything odd in the original

Found while porting, reported here, not changed there:

- `relu()` returns the int `0` for a negative input, so a value's type depends on its
  sign, and `-relu(x)` has no sign.
- `tanh()` overflows for inputs above 354.89, where `math.tanh` would return 1.0.
- A hidden layer of one neuron returns a bare `Value`, so `MLP(n, [1, k])` raises
  `TypeError` in the next layer.
- A neuron pairs weights and inputs with `zip`, so an input of the wrong length is
  silently cut short.
- The exponent type check in `__pow__` is an `assert`, which `python -O` removes.
- `backward()` recurses and fails at about 1,000 levels, and whether a graph near that
  depth fails can depend on where its nodes sit in memory.
- The set of children makes gradients depend, in their last bits (and in rare
  ill-conditioned graphs beyond that), on where objects sit in memory.
- A graph that uses `0**0` (from `relu`'s int 0) cannot be backpropagated: the gradient
  of that power is `0 * 0**-1`, which raises `ZeroDivisionError`.

## Limitations

- No complex numbers: where Python makes one, the port returns `Error::Complex`.
- An int exponent too large for Python to finish (`2 ** (10**30)`) returns
  `Error::Overflow` in the port; Python runs until it is out of memory.
- Recorded and replayed on one arm64 machine under macOS, with Python 3.11.4 (the
  white-box measures on 3.14.7, the benchmark on 3.14.7) and Rust
  1.99.0. `pow` and `exp` call the platform's C library on both sides.

## Project layout

```text
src/value.rs        Value: the graph, the operations and backward()
src/number.rs       a node's data: Python's float or int, with Python's mixed arithmetic
src/bigint.rs       integers of any size
src/pyfloat.rs      Python's float rules: float_pow, math.exp, repr, %.4f
src/pyrandom.rs     random.seed and random.uniform (Mersenne Twister)
src/nn.rs           Neuron, Layer, MLP
src/viz.rs          trace and draw_dot
src/adapter.rs      the JSON-lines protocol the replay talks to
src/json.rs         a small JSON reader and writer
tests/tapes.rs      replays every tape in shadow/
shadow/             the tapes, the layout-dependent calls, coverage and verification.json
fuzz/               the wrapper, the generators and the recorder script
qa/                 the release-testing spec, report and white-box data
bench/              the speed comparison
verify.sh           reproduces verification.json
LOG.md              each iteration of the replay loop
```

## Licence

MIT, as the original. See [LICENSE](https://github.com/Pushkal-Gupta/pgchangeling-micrograd-rs/blob/main/LICENSE): the copyright is Pushkal Gupta's.
