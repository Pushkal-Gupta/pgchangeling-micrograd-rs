# Release testing: pgchangeling-micrograd 0.1.1

Port of micrograd (github.com/Pushkal-Gupta/micrograd) a0e1b7a to rust. Verdict: **pass**, 2026-12-10.

| Technique | Family | Result | Cases | Passed | Measure |
|---|---|---|---:|---:|---|
| ep | black | ok | 138 | 138 | cases matching the original: 138 of 138 |
| bva | black | ok | 109 | 109 | cases matching the original: 109 of 109 |
| decision | black | ok | 14 | 14 | cases matching the original: 14 of 14 |
| state | black | ok | 19 | 19 | transitions exercised: 7 of 7 |
| usecase | black | ok | 9 | 9 | cases matching the original: 9 of 9 |
| errorguess | black | ok | 181 | 181 | cases matching the original: 181 of 181 |
| pairwise | black | ok | 151 | 151 | value pairs covered by the rows: 922 of 922 |
| fuzz | black | ok | 1200 | 1200 | cases matching the original: 1200 of 1200 |
| statement | white | ok | 33354 | 33354 | lines of the ported functions run on the original: 110 of 110 |
| branch | white | ok | 33354 | 33354 | branches of the ported functions taken on the original: 24 of 24 |
| path | white | ok | 33354 | 33354 | basis paths taken (V = cyclomatic complexity per function): 32 of 36 |
| condition | white | ok | 33354 | 33354 | condition outcomes seen (each atomic condition true and false): 12 of 12 |
| mcc | white | ok | 33354 | 33354 | condition combinations seen (short-circuit vectors, decisions with at most 4 conditions): 12 of 12 |
| mcdc | white | ok | 33354 | 33354 | conditions shown to independently affect their decision: 6 of 6 |
| loop | white | ok | 33354 | 33354 | loop iteration classes reached (0, 1, 2, many): 25 of 28 |
| dataflow | white | ok | 33354 | 33354 | def-use pairs exercised (all-uses: c-uses, and p-uses per branch): 116 of 116 |
| mutation | white | ok | 300 | 211 | mutants killed: 211 of 253 |
| static | white | ok | 1 | 1 | open findings (of all findings): 0 of 0 |
| matrix | gray | ok | 6 | 6 | functions at the depth their risk requires: 6 of 6 |
| regression | gray | ok | 33349 | 33349 | calls matching on every tape: 33349 of 33349 |
| pattern | gray | ok | 178 | 178 | cases matching the original: 178 of 178 |
| oat | gray | ok | 81 | 81 | cases matching the original: 81 of 81 |
| artifact | gray | ok | 33350 | 33350 | tape calls and examples passing on the installed artifact: 33350 of 33350 |
| security | gray | ok | 37 | 37 | security checks passed: 3 of 3 |

## Details

### ep

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/ep.jsonl`. Side: both.


### bva

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/bva.jsonl`. Side: both.


### decision

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/decision.jsonl`. Side: both.


### state

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/state.jsonl`. Side: both.


### usecase

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/usecase.jsonl`. Side: both.


### errorguess

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/errorguess.jsonl`. Side: both.


### pairwise

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/pairwise.jsonl`. Side: both.

- the rows cover 922 of 922 value pairs

### fuzz

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/fuzz.jsonl`. Side: both.

- seed 0, 200 case(s) per function

### statement

Bar: Every reachable line of each ported function runs on the original under the tapes, or is listed with a reason; the port's unreached lines are listed.
Tape: `shadow/qa/*.jsonl`. Side: both.

- 110 of 110 lines of the ported functions run on the original. On the port (lcov): 1668 of 1807 lines, 309 of 360 branches
- 139 unreached block(s) listed in the detail. Detail: qa/white/statement.json.

### branch

Bar: Every branch of each ported function is taken on the original, or listed with a reason; the port's branch coverage is reported where its tool has it.
Tape: `shadow/qa/*.jsonl`. Side: both.

- 24 of 24 branches of the ported functions taken on the original. On the port (lcov): 1668 of 1807 lines, 309 of 360 branches
- 139 unreached block(s) listed in the detail. Detail: qa/white/branch.json. Nested functions (measured with sys.monitoring, qa/white/nested.json): Code/valueClass.py:105 build_topo: loop entries by iterations {'0': 1613871, '1': 642772, '2': 1977095, 'many': 16453}
- Visualize/visualizeGraph.py:10 build: loop entries by iterations {'0': 1256, '1': 19019, '2': 13962, 'many': 11}. Code/valueClass.py:105 build_topo: branch outcomes L106@12 left+right, L108@76 left+right
- Visualize/visualizeGraph.py:10 build: branch outcomes L11@12 left+right, L13@76 left+right.

### path

Bar: Each ported function's basis set (V linearly independent paths, McCabe) is taken, or each path not taken is listed with a reason. Full path coverage is infinite once a loop can repeat, so the basis set is the measure.
Tape: `shadow/qa/*.jsonl`. Side: original.

- 32 of 36 basis paths taken (V = cyclomatic complexity per function). Unreached, 0 without a reason: Code.valueClass:Value.backward#P2, Code.neuralNet:MLP.zero_grad#P2, Visualize.visualizeGraph:draw_dot#P3, Visualize.visualizeGraph:draw_dot#P4. 11035 call(s) left through an exception or a finally block and are not counted as paths. Detail: qa/white/path.json.

### condition

Bar: Every atomic condition in the ported functions is seen both true and false on the original, or listed with a reason.
Tape: `shadow/qa/*.jsonl`. Side: original.

- 12 of 12 condition outcomes seen (each atomic condition true and false). Detail: qa/white/condition.json. Nested functions (measured with sys.monitoring, qa/white/nested.json): Code/valueClass.py:105 build_topo: loop entries by iterations {'0': 1613871, '1': 642772, '2': 1977095, 'many': 16453}
- Visualize/visualizeGraph.py:10 build: loop entries by iterations {'0': 1256, '1': 19019, '2': 13962, 'many': 11}. Code/valueClass.py:105 build_topo: branch outcomes L106@12 left+right, L108@76 left+right
- Visualize/visualizeGraph.py:10 build: branch outcomes L11@12 left+right, L13@76 left+right.

### mcc

Bar: Every feasible combination of condition values (as Python's short-circuit evaluation can produce them) is seen for each decision with at most 4 conditions, or listed with a reason; larger decisions are reported.
Tape: `shadow/qa/*.jsonl`. Side: original.

- 12 of 12 condition combinations seen (short-circuit vectors, decisions with at most 4 conditions). A vector shows T, F or - (not evaluated) per condition. Detail: qa/white/mcc.json.

### mcdc

Bar: Each atomic condition has an independence pair on the original: unique-cause MC/DC (other conditions equal, short-circuited ones as don't-care), else masking MC/DC; or it is listed with a reason. Measured on the original only.
Tape: `shadow/qa/*.jsonl`. Side: original.

- 6 of 6 conditions shown to independently affect their decision. 6 unique-cause, 0 masking. Measured on the original only: no MC/DC tool for the port's language is wired in. Detail: qa/white/mcdc.json.

### loop

Bar: Each for and while loop in the ported functions runs 0, 1, 2 and many (3 or more) times on the original where feasible; an infeasible class is listed with a reason. Comprehensions are not counted as loops.
Tape: `shadow/qa/*.jsonl`. Side: original.

- 25 of 28 loop iteration classes reached (0, 1, 2, many). Unreached, 0 without a reason: Code.valueClass:Value.backward@L113:0, Code.neuralNet:MLP.zero_grad@L63:0, Visualize.visualizeGraph:draw_dot@L23:0. Most iterations seen in one entry: 65918. Detail: qa/white/loop.json. Nested functions (measured with sys.monitoring, qa/white/nested.json): Code/valueClass.py:105 build_topo: loop entries by iterations {'0': 1613871, '1': 642772, '2': 1977095, 'many': 16453}
- Visualize/visualizeGraph.py:10 build: loop entries by iterations {'0': 1256, '1': 19019, '2': 13962, 'many': 11}. Code/valueClass.py:105 build_topo: branch outcomes L106@12 left+right, L108@76 left+right
- Visualize/visualizeGraph.py:10 build: branch outcomes L11@12 left+right, L13@76 left+right.

### dataflow

Bar: All-uses: every def-use pair of a local variable in the ported functions is exercised on the original, or listed with a reason (all-defs follows).
Tape: `shadow/qa/*.jsonl`. Side: original.

- 116 of 116 def-use pairs exercised (all-uses: c-uses, and p-uses per branch). All-defs: 84 of 84 definitions reach a use. Definitions never used: Code.valueClass:Value.backward:visited@L104. Detail: qa/white/dataflow.json.

### mutation

Bar: the mutation score is reported and every surviving mutant is classified as equivalent or unreachable with a reason.
Tape: `shadow/*.jsonl`. Side: port.

- 300 mutant(s): 211 killed, 42 survived, 37 in test code, 3 unviable, 7 timed out; score 83.4%
- a sample of 300 of the 849 mutants of src/ (seed 1), driven by the five main tapes (pgchangeling mutate --sample)
- kills by tape: {'shadow/depth.jsonl': 59, 'shadow/edge.jsonl': 196, 'shadow/holdout.jsonl': 144, 'shadow/random.jsonl': 143, 'shadow/suite.jsonl': 126}
- 37 mutant(s) inside #[cfg(test)] modules change a test, not the port, and are left out of the score
- 9 mutant(s) the tapes left alive are killed by the crate's own unit or doc tests (qa/unit_kills.py) and counted as killed: src/bigint.rs:142 removed '!': killed by cargo test --lib; src/json.rs:103 '1' -> '2': killed by cargo test --lib; src/json.rs:131 '1' -> '2': killed by cargo test --lib; src/pyrandom.rs:21 '0' -> '1': killed by cargo test --lib; src/value.rs:78 '1' -> '2': killed by cargo test --lib; src/value.rs:93 '9' -> '8': killed by cargo test --lib; src/value.rs:95 '1' -> '0': killed by cargo test --lib; src/viz.rs:57 removed '!': killed by cargo test --lib; src/viz.rs:91 '||' -> '&&': killed by cargo test --lib
- every survivor is classified in qa/spec.toml ([[survivor]], 42 entries); earlier runs and the calls added for their survivors are in LOG.md
- timed-out mutants count as neither killed nor survived

### static

Bar: Zero findings at the strict setting on the port, or each one suppressed with a reason; every tool ran.

- 0 open finding(s) of 0. Tools: clippy clippy 0.1.99. Detail: qa/white/static.json.

### matrix

Bar: each function has at least the cases its risk level requires (low 5, medium 20, high 40), and every one of them matches.

- micrograd_calls:expr risk 3x3=9 high: needs 40, has 22318, 22318 match
- micrograd_calls:neuron risk 2x3=6 high: needs 40, has 2226, 2226 match
- micrograd_calls:layer risk 2x2=4 medium: needs 20, has 1706, 1706 match
- micrograd_calls:mlp_forward risk 3x3=9 high: needs 40, has 3053, 3053 match
- micrograd_calls:mlp_train risk 3x3=9 high: needs 40, has 2782, 2782 match
- micrograd_calls:draw risk 2x1=2 low: needs 5, has 1264, 1264 match

### regression

Bar: the impacted functions' calls replay first, then every tape replays, and every call matches.
Tape: `shadow/qa/*.jsonl`. Side: both.

- no release tag yet: every function counts as impacted
- impacted: micrograd_calls:expr, micrograd_calls:neuron, micrograd_calls:layer, micrograd_calls:mlp_forward, micrograd_calls:mlp_train, micrograd_calls:draw
- impacted first: 33349 of 33349 call(s) match
- then everything: 33349 of 33349 call(s) on 14 tape(s) match

### pattern

Bar: every generated case runs on the original and the port gives the same answer.
Tape: `shadow/qa/pattern.jsonl`. Side: both.

- float from LOG.md: "`0`, which has no sign. The port's data became a `Number`: a float, or a Python int of"
- bigint from LOG.md: "any size (`src/bigint.rs`), with Python's mixed arithmetic. From `0**0` (the int 1) the"
- unicode from LOG.md: 'the line as UTF-8 for every character of a string, which is quadratic on the 100,000-op'

### oat

Bar: every generated case runs on the original, meets any outcome the spec states, and the port gives the same answer.
Tape: `shadow/qa/oat.jsonl`. Side: both.

- micrograd_calls:expr: L9, 9 runs for levels [3, 3, 3, 3]
- micrograd_calls:neuron: L9, 9 runs for levels [3, 3, 3, 2]
- micrograd_calls:layer: L9, 9 runs for levels [3, 3, 3, 3]
- micrograd_calls:mlp_forward: L18, 18 runs for levels [3, 3, 3, 3, 3, 2]
- micrograd_calls:mlp_train: L27, 27 runs for levels [3, 3, 3, 3, 3, 3, 3, 1, 2]
- micrograd_calls:draw: L9, 9 runs for levels [3, 3, 3]

### artifact

Bar: the release artifact builds, installs in a fresh environment, and the installed copy passes every tape and README example.
Tape: `shadow/qa/*.jsonl`. Side: artifact.

- build: cargo package --quiet --allow-dirty --no-verify --target-dir "{work}/target" -> exit 0
- prepare: cargo build --release --quiet --bin pgchangeling-adapter -> exit 0
- tapes on the installed copy: 33349 of 33349 call(s) match
- cargo test --doc in the packaged crate -> exit 0
- README examples: 1 of 1 pass

### security

Bar: no known vulnerable dependency, no input taking over 1 s on a 100 KB adversarial string, no crash or hang on a 10 MB input within the time and memory limits, no secret or stray file in the package.

- dependency audit not run: The crate has no dependencies (Cargo.lock lists only the crate itself), so there is no dependency to audit.
- micrograd_calls:expr leaves at about 10 MB: answered in 5.8s, peak 1195 MiB
- micrograd_calls:expr ops at about 10 MB: answered in 2.3s, peak 289 MiB
- micrograd_calls:expr backward at about 10 MB: answered in 0.0s, peak 1 MiB
- micrograd_calls:expr root at about 10 MB: answered in 0.0s, peak 1 MiB
- micrograd_calls:neuron seed at about 10 MB: answered in 0.0s, peak 2 MiB
- micrograd_calls:neuron nin at about 10 MB: answered in 0.0s, peak 1 MiB
- micrograd_calls:neuron x at about 10 MB: answered in 2.0s, peak 358 MiB
- micrograd_calls:layer seed at about 10 MB: answered in 0.0s, peak 2 MiB
- micrograd_calls:layer nin at about 10 MB: answered in 0.0s, peak 1 MiB
- micrograd_calls:layer nout at about 10 MB: answered in 0.0s, peak 1 MiB
- micrograd_calls:layer x at about 10 MB: answered in 2.4s, peak 358 MiB
- micrograd_calls:mlp_forward seed at about 10 MB: answered in 0.0s, peak 2 MiB
- micrograd_calls:mlp_forward nin at about 10 MB: answered in 0.0s, peak 1 MiB
- micrograd_calls:mlp_forward nouts at about 10 MB: answered in 2.1s, peak 312 MiB
- micrograd_calls:mlp_forward x at about 10 MB: answered in 2.2s, peak 404 MiB
- micrograd_calls:mlp_forward params at about 10 MB: answered in 2.0s, peak 289 MiB
- micrograd_calls:mlp_train seed at about 10 MB: answered in 0.0s, peak 2 MiB
- micrograd_calls:mlp_train nin at about 10 MB: answered in 0.0s, peak 1 MiB
- micrograd_calls:mlp_train nouts at about 10 MB: answered in 1.6s, peak 312 MiB
- micrograd_calls:mlp_train xs at about 10 MB: answered in 1.6s, peak 287 MiB
- micrograd_calls:mlp_train ys at about 10 MB: answered in 2.3s, peak 314 MiB
- micrograd_calls:mlp_train steps at about 10 MB: answered in 0.0s, peak 1 MiB
- micrograd_calls:mlp_train loss at about 10 MB: answered in 0.3s, peak 34 MiB
- micrograd_calls:draw leaves at about 10 MB: answered in 3.9s, peak 774 MiB
- micrograd_calls:draw ops at about 10 MB: answered in 1.9s, peak 287 MiB
- micrograd_calls:draw labels at about 10 MB: answered in 2.8s, peak 287 MiB
- backtracking probe: 8 of 8 adversarial 100 KB input(s) answered within 1s
- scanned pgchangeling-micrograd-0.1.0.crate: no secrets or stray files

## Tools

- cargo: cargo 1.99.0 (5f94df478 2026-08-27) (Homebrew)
- clippy: clippy 0.1.99
- coverage: 7.18.0
- coverage.py: 7.18.0
- git: git version 2.50.1 (Apple Git-155)
- lcov: lcov
- pgchangeling: 0.3.0
- pydantic: 2.14.4
- python: 3.11.4
- uv: uv 0.13.6 (329bf9448 2026-10-26 aarch64-apple-darwin)
