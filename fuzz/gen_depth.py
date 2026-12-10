"""Plans of graphs at the recursion limit, for shadow/depth.jsonl.

    python fuzz/gen_depth.py chains OUT.jsonl SEED N   # the tape used seed 99173, N 400
    python fuzz/gen_depth.py skip OUT.jsonl            # 25 graphs
    python fuzz/gen_depth.py mix OUT.jsonl SEED N      # the tape used seed 60601, N 240

Whether Python's recursive backward() fails on such a graph depends on the order in which
it walks each node's two children, which follows memory addresses. The families separate
rules for that order:

- chains: 988 to 1,000 ops along one path with a few sub(i, 0) nodes (a short path back
  to the leaf) or skip adds add(i, i - r);
- skip: add(i, i - 1) chains of 1,200 to 1,800 ops, where the path a walk takes is
  between half and all of the ops;
- mix: add or mul of i and i - r (r of 1 to 3) chains, chains of mostly skip adds, and
  chains of 990 to 1,000 ops with up to 5 sub(i, 0) nodes.

Each plan is recorded under ten layouts (fuzz/record.py --pad N) and split with
fuzz/layouts.py; the tape in shadow/ is the three plans recorded in this order after three
graphs from an independent audit.
"""

from __future__ import annotations

import json
import random
import sys


def chains(out, rng: random.Random, count: int) -> None:
    for _ in range(count):
        length = rng.randint(988, 1000)
        k = rng.choice([0, 1, 1, 2, 2, 3, 4, 6, 10])
        kind = rng.choice(["sub", "sub", "skip", "both"])
        ops = []
        pos = set(rng.sample(range(1, length), k))
        for i in range(length):
            if i == 0:
                ops.append(rng.choice([["tanh", 0], ["add_c", 0, 1e-3], ["mul_c", 0, 1.0001],
                                       ["neg", 0]]))
            elif i in pos:
                if kind == "sub" or (kind == "both" and rng.random() < .5):
                    ops.append(["sub", i, 0])
                else:
                    ops.append(["add", i, max(0, i - rng.randint(1, 30))])
            else:
                ops.append(rng.choice([["tanh", i], ["add_c", i, 1e-3], ["mul_c", i, 1.0001],
                                       ["neg", i], ["add", i, i]]))
        out.write(json.dumps({"fn": "expr", "args": [[rng.uniform(-.1, .1)], ops],
                              "kwargs": {}}) + "\n")


def skip(out) -> None:
    for n in range(1200, 1801, 25):
        ops = [["tanh", 0], ["tanh", 1]] + [["add", i, i - 1] for i in range(2, n)]
        out.write(json.dumps({"fn": "expr", "args": [[0.01], ops], "kwargs": {}}) + "\n")


def mix(out, rng: random.Random, count: int) -> None:
    def w(ops, lv=None):
        out.write(json.dumps({"fn": "expr", "args": [[lv if lv is not None
                                                      else rng.uniform(-.1, .1)], ops],
                              "kwargs": {}}) + "\n")
    for _ in range(count):
        fam = rng.choice(["fib", "fibmix", "chain"])
        if fam == "fib":
            n = rng.randint(1100, 1700)
            r = rng.choice([1, 2, 3])
            ops = [["tanh", 0]] + [["tanh", i] for i in range(1, r + 1)]
            ops += [[rng.choice(["add", "mul"]), i, i - r] for i in range(len(ops), n)]
            w(ops, rng.uniform(-.01, .01))
        elif fam == "fibmix":
            n = rng.randint(1000, 1600)
            ops = [["tanh", 0], ["tanh", 1]]
            for i in range(2, n):
                k = rng.random()
                ops.append(["add", i, i - rng.randint(1, 4)] if k < .6 else
                           rng.choice([["tanh", i], ["add_c", i, 1e-3], ["neg", i]]))
            w(ops, rng.uniform(-.01, .01))
        else:
            length = rng.randint(990, 1000)
            k = rng.choice([0, 1, 2, 3, 5])
            pos = set(rng.sample(range(1, length), k))
            ops = []
            for i in range(length):
                ops.append(["sub", i, 0] if i in pos else
                           rng.choice([["tanh", i], ["add_c", i, 1e-3], ["mul_c", i, 1.0001],
                                       ["neg", i], ["add", i, i]]))
            w(ops)


def main() -> int:
    kind, path = sys.argv[1], sys.argv[2]
    with open(path, "w", encoding="utf-8") as out:
        if kind == "chains":
            chains(out, random.Random(int(sys.argv[3])), int(sys.argv[4]))
        elif kind == "skip":
            skip(out)
        elif kind == "mix":
            mix(out, random.Random(int(sys.argv[3])), int(sys.argv[4]))
        else:
            print(f"unknown family {kind}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
