"""Time the original Python engine on three workloads; bench.rs times the port on the same.

    MICROGRAD_SRC=/path/to/micrograd python bench/bench.py

Each workload runs five times; the best time is printed with a checksum (the last loss or
the sum of grads), which the Rust side must print too.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ["MICROGRAD_SRC"])
from Code.neuralNet import MLP, Neuron  # noqa: E402
from Code.valueClass import Value  # noqa: E402

DATA = json.loads((Path(__file__).parent / "inputs.json").read_text())
XS = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, -1.0, -1.0]]
YS = [1.0, -1.0, -1.0, 1.0]


def demo_training() -> float:
    """demo.ipynb: MLP(2, [16, 16, 1]) after random.seed(1337), 10 steps of the SVM loss
    on the 100 moons points."""
    random.seed(1337)
    model = MLP(2, [16, 16, 1])
    total = None
    for k in range(10):
        inputs = [list(map(Value, row)) for row in DATA["xs"]]
        scores = list(map(model, inputs))
        losses = [(1 + -yi * si).relu() for yi, si in zip(DATA["ys"], scores)]
        data_loss = sum(losses) * (1.0 / len(losses))
        reg_loss = 1e-4 * sum(p * p for p in model.parameters())
        total = data_loss + reg_loss
        model.zero_grad()
        total.backward()
        lr = 1.0 - 0.9 * k / 100
        for p in model.parameters():
            p.data -= lr * p.grad
    assert total is not None
    return total.data


def advanced_training() -> float:
    """micrograd_advanced.ipynb: MLP(3, [4, 4, 1]), 50 steps of 0.05 on four points."""
    random.seed(1337)
    n = MLP(3, [4, 4, 1])
    loss = None
    for _ in range(50):
        ypred = [n(x) for x in XS]
        loss = sum((yout - ygd) ** 2 for ygd, yout in zip(YS, ypred))
        n.zero_grad()
        loss.backward()
        for p in n.parameters():
            p.data += -0.05 * p.grad
    assert loss is not None
    return loss.data


def neurons() -> float:
    """10,000 times: Neuron(3) forward and backward on [2, 3, -1]."""
    random.seed(1337)
    total = 0.0
    for _ in range(10_000):
        n = Neuron(3)
        y = n([2.0, 3.0, -1.0])
        y.backward()
        total += sum(p.grad for p in n.parameters())
    return total


def main() -> int:
    for name, fn in [("demo_training", demo_training), ("advanced_training", advanced_training),
                     ("neurons", neurons)]:
        best = float("inf")
        check = 0.0
        for _ in range(5):
            t = time.perf_counter()
            check = fn()
            best = min(best, time.perf_counter() - t)
        print(f"{name}: {best * 1000:.1f} ms (checksum {check!r})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
