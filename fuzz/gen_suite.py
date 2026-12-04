"""Write the suite plan: the examples in the original's notebooks and READMEs, as calls.

    python fuzz/gen_suite.py OUT.jsonl LONG.jsonl

Each example becomes one call of micrograd_calls.py (an expression as leaves and ops, a
network by its seed), with the numbers the notebook uses. The dataset of demo.ipynb is
make_moons(n_samples=100, noise=0.1) after np.random.seed(1337), as in the notebook, so
this script needs numpy and scikit-learn; the plan it writes holds the numbers.

The notebook's full run, 100 training steps, takes the original about 40 seconds, longer
than the 30 seconds a replay waits for one answer, so it goes to LONG.jsonl (recorded as
shadow/long/demo.jsonl) and the suite holds the first 20 steps.
"""

from __future__ import annotations

import json
import sys
from typing import Any

XS = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, -1.0, -1.0]]
YS = [1.0, -1.0, -1.0, 1.0]
BIAS = 6.8813735870195432


def call(fn: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"fn": fn, "args": list(args), "kwargs": kwargs}


def f_of_x(x: float) -> dict[str, Any]:
    # micrograd_basics.ipynb: f(x) = 3*x**2 - 4*x + 5, on Values.
    ops = [["pow", 0, 2], ["rmul_c", 3, 1], ["rmul_c", 4, 0], ["sub", 2, 3], ["add_c", 4, 5]]
    return call("expr", [x], ops)


def abc(a: float, b: float, c: float) -> dict[str, Any]:
    # d = a*b + c
    return call("expr", [a, b, c], [["mul", 0, 1], ["add", 3, 2]])


def loss_l(a: float, b: float, c: float, f: float) -> dict[str, Any]:
    # e = a*b; d = e + c; L = d * f
    return call("expr", [a, b, c, f], [["mul", 0, 1], ["add", 4, 2], ["mul", 5, 3]])


NEURON_OPS = [["mul", 0, 2], ["mul", 1, 3], ["add", 5, 6], ["add", 7, 4], ["tanh", 8]]
NEURON_EXP_OPS = [["mul", 0, 2], ["mul", 1, 3], ["add", 5, 6], ["add", 7, 4],
                  ["rmul_c", 2, 8], ["exp", 9], ["sub_c", 10, 1], ["add_c", 10, 1],
                  ["div", 11, 12]]


def long_plan() -> list[dict[str, Any]]:
    import numpy as np
    from sklearn.datasets import make_moons

    np.random.seed(1337)
    x, y = make_moons(n_samples=100, noise=0.1)
    y = y * 2 - 1
    xs = [[float(v) for v in row] for row in x]
    ys = [float(v) for v in y]
    return [call("mlp_train", 1337, 2, [16, 16, 1], xs, ys, 100, lr=None, loss="svm")]


def plan() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # micrograd_basics.ipynb
    h9, h7 = 0.000000001, 0.0000001
    out += [f_of_x(3.0), f_of_x(3.0 + h9), f_of_x(2 / 3), f_of_x(2 / 3 + h7)]
    out += [f_of_x(x / 4) for x in range(-20, 20)]  # np.arange(-5, 5, 0.25)
    h = 0.0001
    out += [abc(2.0, -3.0, 10.0), abc(2.0 + h, -3.0, 10.0), abc(2.0, -3.0 + h, 10.0),
            abc(2.0, -3.0, 10.0 + h)]
    out += [loss_l(2.0, -3.0, 10.0, -2.0)]
    h5 = 0.00001
    out += [loss_l(2.0 + h5, -3.0, 10.0, -2.0), loss_l(2.0, -3.0, 10.0 + h5, -2.0)]
    # the nudge: a.data += 0.001 * a.grad for a, b, c, f, then the forward pass again
    out += [loss_l(2.0 + 0.001 * 6.0, -3.0 + 0.001 * -4.0, 10.0 + 0.001 * -2.0,
                   -2.0 + 0.001 * 4.0)]
    out += [loss_l(a / 4, -3.0, 10.0, -2.0) for a in range(-24, 24)]  # np.arange(-6, 6, .25)
    out += [loss_l(2.0, b / 4, 10.0, -2.0) for b in range(-24, 24)]
    neuron_leaves = [2.0, 0.0, -3.0, 1.0, BIAS]
    out += [call("expr", neuron_leaves, NEURON_OPS),
            call("expr", neuron_leaves, NEURON_OPS, backward=0)]
    out += [call("draw", neuron_leaves, NEURON_OPS, labels=["x1", "x2", "w1", "w2", "b"]),
            call("draw", neuron_leaves, NEURON_OPS, backward=0,
                 labels=["x1", "x2", "w1", "w2", "b"])]
    # Example 1 (b = a + a) and Example 2 (f = (a*b) * (a+b))
    out += [call("expr", [3.0], [["add", 0, 0]]), call("expr", [2.0], [["add", 0, 0]]),
            call("draw", [3.0], [["add", 0, 0]], labels=["a"]),
            call("expr", [-2.0, 3.0], [["mul", 0, 1], ["add", 0, 1], ["mul", 2, 3]]),
            call("draw", [-2.0, 3.0], [["mul", 0, 1], ["add", 0, 1], ["mul", 2, 3]],
                 labels=["a", "b"])]
    # micrograd_intermediate.ipynb
    out += [call("expr", [2.0], [["add_c", 0, 1]]), call("expr", [2.0], [["mul_c", 0, 2]]),
            call("expr", [2.0], [["rmul_c", 2, 0]]), call("expr", [2.0], [["radd_c", 2, 0]]),
            call("expr", [2.0], [["exp", 0]]), call("expr", [2.0, 4.0], [["div", 0, 1]]),
            call("expr", [2.0, 4.0], [["sub", 0, 1]])]
    out += [call("expr", neuron_leaves, NEURON_EXP_OPS),
            call("draw", neuron_leaves, NEURON_EXP_OPS,
                 labels=["x1", "x2", "w1", "w2", "b"])]
    for seed in (0, 1, 42, 1337):
        out += [call("neuron", seed, 2, [2.0, 3.0]),
                call("layer", seed, 2, 3, [2.0, 3.0]),
                call("mlp_forward", seed, 3, [4, 4, 1], [2.0, 3.0, -1.0], backward=True)]
        # predictions, loss, backward and two steps of 0.01 without zeroing the grads
        out += [call("mlp_forward", seed, 3, [4, 4, 1], x) for x in XS]
        out += [call("mlp_train", seed, 3, [4, 4, 1], XS, YS, k, lr=0.01, zero_grad=False)
                for k in (1, 2, 3)]
    # micrograd_advanced.ipynb: 50 steps of 0.05, grads zeroed each step
    for seed in (0, 1, 1337, 2026):
        out.append(call("mlp_train", seed, 3, [4, 4, 1], XS, YS, 50, lr=0.05))
    # visualizeGraph.ipynb and Visualize/demoVisualize.py
    out += [call("expr", [1.0], [["mul_c", 0, 2], ["add_c", 1, 1], ["relu", 2]]),
            call("draw", [1.0], [["mul_c", 0, 2], ["add_c", 1, 1], ["relu", 2]]),
            call("neuron", 1337, 2, [1.0, -2.0], as_values=True),
            call("draw", [2.0, 0.0, -3.0, 1.0, 6.881373587], NEURON_OPS,
                 labels=["x1", "x2", "w1", "w2", "b"])]
    # Code/README.md
    out += [call("expr", [2.0, -1.0], [["mul", 0, 1], ["tanh", 2]])]
    # demo.ipynb: make_moons, MLP(2, [16, 16, 1]) after random.seed(1337), the SVM
    # max-margin loss with L2 1e-4, learning rate 1.0 - 0.9*k/100, full batch.
    import numpy as np
    from sklearn.datasets import make_moons

    np.random.seed(1337)
    x, y = make_moons(n_samples=100, noise=0.1)
    y = y * 2 - 1
    xs = [[float(v) for v in row] for row in x]
    ys = [float(v) for v in y]
    out.append(call("mlp_train", 1337, 2, [16, 16, 1], xs, ys, 1, lr=None, loss="svm"))
    out.append(call("mlp_train", 1337, 2, [16, 16, 1], xs, ys, 20, lr=None, loss="svm"))
    # the notebook's grid of scores, here on the untrained model at a few grid points
    out += [call("mlp_forward", 1337, 2, [16, 16, 1], [gx / 2, gy / 2])
            for gx in range(-4, 5, 2) for gy in range(-3, 4, 3)]
    return out


def main() -> int:
    for path, calls in ((sys.argv[1], plan()), (sys.argv[2], long_plan())):
        with open(path, "w", encoding="utf-8") as f:
            for c in calls:
                f.write(json.dumps(c) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
