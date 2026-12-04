"""Write a plan of random calls for the random and holdout tapes.

    python fuzz/gen_random.py OUT.jsonl COUNT SEED

The same COUNT and SEED always give the same plan. About 70% of the calls are expr()
graphs: 1 to 6 leaves and 1 to 60 ops (most of them 12 or fewer), the operands drawn mostly from recent nodes so the
graphs get deep and reuse nodes; constants and leaves from several scales, with zeros,
small integers and the odd huge or tiny number; pow exponents from a list that includes
0, 1, negatives and fractions. The rest are neuron, layer, mlp_forward, mlp_train and draw
calls on small networks, with seeds, sizes and inputs drawn the same way.
"""

from __future__ import annotations

import json
import random
import sys
from typing import Any

BINARY = ["add", "sub", "mul", "div"]
UNARY = ["neg", "tanh", "relu", "exp"]
EXPONENTS: list[Any] = [2, 2, 2, 3, 3, -1, -1, -2, 0, 1, 2.0, 3.0, -1.0, 4, -3, 10, 0.0,
                        0.5, 1.5, -0.5, 0.25, 1e-3]


def number(r: random.Random) -> Any:
    k = r.random()
    if k < 0.45:
        return round(r.uniform(-3, 3), r.choice([1, 2, 6, 17]))
    if k < 0.6:
        return r.randint(-5, 5)
    if k < 0.7:
        return r.choice([0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 1.5, -2.0])
    if k < 0.85:
        return r.uniform(-1, 1) * 10 ** r.randint(-8, 3)
    if k < 0.95:
        return r.gauss(0, 1)
    return r.choice([1e-300, -1e-300, 1e300, 700.0, -700.0, 355.0, 20.0, -20.0])


def exponent(r: random.Random) -> Any:
    if r.random() < 0.9:
        return r.choice(EXPONENTS)
    return r.choice([round(r.uniform(-4, 4), 3), r.randint(-6, 6)])


def pick(r: random.Random, n: int) -> int:
    """An index of an earlier node: mostly one of the last few, sometimes any, and
    sometimes written as a negative index."""
    if r.random() < 0.7:
        i = max(0, n - 1 - int(r.expovariate(0.7)))
    else:
        i = r.randrange(n)
    return i - n if r.random() < 0.1 else i


def graph(r: random.Random, nleaves: int, nops: int) -> tuple[list[Any], list[list[Any]]]:
    leaves = [number(r) for _ in range(nleaves)]
    ops: list[list[Any]] = []
    n = nleaves
    for _ in range(nops):
        k = r.random()
        if k < 0.45:
            ops.append([r.choice(BINARY), pick(r, n), pick(r, n)])
        elif k < 0.65:
            name = r.choice(BINARY)
            if r.random() < 0.5:
                ops.append([name + "_c", pick(r, n), number(r)])
            else:
                ops.append(["r" + name + "_c", number(r), pick(r, n)])
        elif k < 0.75:
            ops.append(["pow", pick(r, n), exponent(r)])
        else:
            ops.append([r.choice(UNARY), pick(r, n)])
        n += 1
    return leaves, ops


def expr_call(r: random.Random) -> dict[str, Any]:
    k = r.random()
    nops = r.randint(1, 12) if k < 0.6 else r.randint(13, 25) if k < 0.9 else r.randint(26, 60)
    leaves, ops = graph(r, r.randint(1, 6), nops)
    kwargs: dict[str, Any] = {}
    k = r.random()
    if k < 0.08:
        kwargs["backward"] = r.choice([0, 2, 3])
    if r.random() < 0.1:
        kwargs["root"] = pick(r, len(leaves) + len(ops))
    return {"fn": "expr", "args": [leaves, ops], "kwargs": kwargs}


def inputs(r: random.Random, n: int) -> list[Any]:
    return [number(r) if r.random() < 0.2 else round(r.uniform(-2, 2), 4) for _ in range(n)]


def sizes(r: random.Random) -> list[int]:
    hidden = [r.choice([1, 2, 2, 3, 3, 4, 4, 5, 5, 5]) for _ in range(r.randint(0, 3))]
    return hidden + [r.choice([1, 1, 2])]


def nn_call(r: random.Random) -> dict[str, Any]:
    seed = r.randint(0, 2**32)
    k = r.random()
    nin = r.randint(0, 4)
    if k < 0.2:
        return {"fn": "neuron", "args": [seed, nin, inputs(r, nin + r.choice([0, 0, 0, -1, 1]))],
                "kwargs": {"as_values": r.random() < 0.5}}
    if k < 0.35:
        return {"fn": "layer", "args": [seed, nin, r.randint(0, 4), inputs(r, nin)],
                "kwargs": {}}
    if k < 0.65:
        nouts = sizes(r)
        kwargs: dict[str, Any] = {"backward": r.random() < 0.6}
        if r.random() < 0.3:
            kwargs["params"] = [number(r) for _ in range(r.randint(0, 30))]
        return {"fn": "mlp_forward", "args": [seed, nin, nouts, inputs(r, nin)],
                "kwargs": kwargs}
    if k < 0.9:
        nin = r.randint(1, 3)
        nouts = [r.randint(1, 4) for _ in range(r.randint(0, 2))] + [1]
        rows = r.randint(1, 5)
        xs = [inputs(r, nin) for _ in range(rows)]
        ys = [r.choice([1.0, -1.0]) if r.random() < 0.7 else round(r.uniform(-1, 1), 3)
              for _ in range(rows)]
        loss = r.choice(["mse", "mse", "svm"])
        kw: dict[str, Any] = {"loss": loss, "zero_grad": r.random() < 0.85}
        if loss == "mse":
            kw["lr"] = r.choice([0.05, 0.01, 0.1, 0.5])
        else:
            kw["lr"] = r.choice([None, 0.1, 1.0])
            kw["alpha"] = r.choice([1e-4, 0.0, 0.01])
        return {"fn": "mlp_train", "args": [seed, nin, nouts, xs, ys, r.randint(0, 6)],
                "kwargs": kw}
    leaves, ops = graph(r, r.randint(1, 4), r.randint(0, 10))
    kw2: dict[str, Any] = {}
    if r.random() < 0.5:
        kw2["labels"] = [r.choice(["a", "b", "x1", "w", "", "bias", "a b"]) for _ in leaves]
    if r.random() < 0.2:
        kw2["backward"] = 0
    return {"fn": "draw", "args": [leaves, ops], "kwargs": kw2}


def plan(count: int, seed: int) -> list[dict[str, Any]]:
    r = random.Random(seed)
    return [expr_call(r) if r.random() < 0.7 else nn_call(r) for _ in range(count)]


def main() -> int:
    out, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with open(out, "w", encoding="utf-8") as f:
        for call in plan(count, seed):
            f.write(json.dumps(call) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
