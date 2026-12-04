"""Write the edge plan: hand-picked calls at the places a port is most likely to differ.

    python fuzz/edge_cases.py OUT.jsonl

Groups, in order: tanh around saturation and overflow; exp around overflow; powers of
negative and zero bases with every kind of exponent; division by zero, tiny and
non-finite numbers; relu at zero and the Python int 0 it returns, and the exact ints that
grow from it; reused nodes and repeated backward passes; deep chains on both sides of the
recursion limit; inputs that are not what the functions expect; networks with odd shapes
and seeds; training corner cases; labels that need quoting in DOT text.
"""

from __future__ import annotations

import json
import sys
from typing import Any

INF, NINF, NAN = "inf", "-inf", "nan"


def call(fn: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"fn": fn, "args": list(args), "kwargs": kwargs}


def unary(name: str, x: Any, **kw: Any) -> dict[str, Any]:
    return call("expr", [x], [[name, 0]], **kw)


def plan() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    # tanh: saturation, the exp(2x) overflow at x > 354.89, infinities and NaN
    tanh_x = [0.0, -0.0, 5e-324, 1e-300, 1e-8, 0.5, 1.0, 10.0, 18.0, 19.0, 20.0, 22.0, 50.0,
              354.0, 354.89, 354.891, 354.9, 355.0, 400.0, 709.0, 710.0, 1e300, 1e308,
              8.988465674311579e307, 8.98846567431158e307, -10.0, -20.0, -354.9, -400.0,
              -1e308, INF, NINF, NAN, 3, -3, 0]
    for x in tanh_x:
        out.append(unary("tanh", x))
        out.append(call("expr", [x], [["tanh", 0], ["tanh", 1]]))
    # exp: overflow just past 709.78, underflow, non-finite
    exp_x = [0.0, 1.0, -1.0, 709.0, 709.78, 709.782712893384, 709.7827128933841, 709.79,
             710.0, -708.0, -745.0, -745.2, -746.0, -1e308, 1e308, INF, NINF, NAN, 1e-320]
    for x in exp_x:
        out.append(unary("exp", x))
        out.append(call("expr", [x], [["exp", 0], ["mul_c", 1, 2.0], ["exp", 2]]))

    # pow: negative and zero bases, every kind of exponent
    bases = [-2.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.0, -1e300, 1e300, -1e-300, 5e-324,
             INF, NINF, NAN, -3]
    exps: list[Any] = [2, 3, -1, -2, 0, 1, 0.5, 1.5, -0.5, 2.0, 3.0, -1.0, 0.0, -0.0,
                       1e-300, 7.0000001, 1e300, 1e16, 1e-5, 123456789.5, INF, NINF, NAN,
                       2**53 + 1, 2**63 - 1, -(2**63), 10**30, -(10**30), 10**400,
                       2**1024, 2**1024 - 2**970, 2**1024 - 2**971]
    for b in bases:
        for e in exps:
            out.append(call("expr", [b], [["pow", 0, e]]))
    # exponents that are not numbers: the original's assert, or the wrapper's refusal
    for e in ["abc", None, [], {}, [2], True, False, "2"]:
        out.append(call("expr", [2.0], [["pow", 0, e]]))
    # pow of a pow, and pow in the middle of a graph (the gradient's own power)
    out += [call("expr", [x], [["pow", 0, 2], ["pow", 1, 0.5], ["mul", 2, 0]])
            for x in [-2.0, -0.0, 0.0, 3.0, 1e-200, 1e200]]
    out += [call("expr", [x], [["pow", 0, -1]]) for x in [1e-310, 1e-308, 5e-324, 1e308]]
    out += [call("expr", [x], [["pow", 0, e]]) for x in [1e-200, 1e200]
            for e in [2, -2, 1.5, -1.5, 0.5]]

    # division
    for num, den in [(1.0, 0.0), (1.0, -0.0), (0.0, 0.0), (1.0, 5e-324), (1.0, 1e-310),
                     (1.0, INF), (1.0, NINF), (1.0, NAN), (INF, INF), (-3.0, 2.0),
                     (1e308, 1e-308), (2.0, 4.0)]:
        out.append(call("expr", [num, den], [["div", 0, 1]]))
        out.append(call("expr", [num], [["div_c", 0, den]]))
        out.append(call("expr", [den], [["rdiv_c", num, 0]]))
    out += [call("expr", [x], [["div", 0, 0]]) for x in [0.0, 2.0, -0.0, INF, NAN]]
    out += [call("expr", [2.0], [["div_c", 0, c]]) for c in [0, 0.0, -0.0, 10**400, 10**308]]

    # relu at zero, and the Python int 0 it returns for a negative input
    for x in [0.0, -0.0, NAN, -1e-300, 5e-324, -5e-324, INF, NINF, 1.0, -1.0, -3]:
        out.append(unary("relu", x))
        out.append(call("expr", [x], [["relu", 0], ["neg", 1], ["mul_c", 2, -1.0]]))
        out.append(call("draw", [x], [["relu", 0], ["neg", 1], ["add", 1, 2]]))
    # ints that grow from relu's 0: 0**0 is the int 1, then exact powers past float range
    grow = [["relu", 0], ["pow", 1, 0], ["add", 2, 2], ["pow", 3, 100], ["pow", 3, 1023]]
    out.append(call("expr", [-1.0], grow))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024]]))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024], ["mul_c", 6, 1.5]]))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024], ["exp", 6]]))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024], ["tanh", 6]]))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024], ["add", 6, 6], ["neg", 7]]))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024], ["mul", 6, 6]]))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024], ["pow", 6, -1]]))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024], ["pow", 6, 0.5]]))
    out.append(call("expr", [-1.0], grow + [["pow", 3, 1024], ["div", 0, 6]]))
    out.append(call("expr", [-1.0, 3.0], [["relu", 0], ["pow", 2, 0], ["add", 3, 3],
                                          ["pow", 4, 400], ["mul", 5, 1]]))
    out.append(call("expr", [-1.0], [["relu", 0], ["pow", 1, 0], ["neg", 2], ["pow", 3, 10**30]]))
    out.append(call("expr", [-1.0], [["relu", 0], ["pow", 1, 0], ["neg", 2],
                                     ["pow", 3, 10**30 + 1]]))
    out.append(call("expr", [-1.0], [["relu", 0], ["pow", 1, 10**30]]))
    out.append(call("expr", [-1.0], [["relu", 0], ["pow", 1, -1]]))
    out.append(call("expr", [-1.0], [["relu", 0], ["pow", 1, 0], ["pow", 2, -2]]))
    out.append(call("expr", [-1.0], [["relu", 0], ["relu", 1], ["tanh", 2], ["exp", 1]]))
    out.append(call("draw", [-1.0], grow))
    out.append(call("draw", [-1.0], grow + [["pow", 3, 1024]]))

    # reused nodes and repeated backward passes
    for ops in ([["add", 0, 0]], [["mul", 0, 0]], [["sub", 0, 0]], [["div", 0, 0]],
                [["mul", 0, 0], ["mul", 1, 0]], [["add", 0, 0], ["add", 1, 1], ["add", 2, 2]],
                [["mul", 0, 1], ["add", 0, 1], ["mul", 2, 3], ["add", 4, 2], ["tanh", 5]]):
        for bw in [0, 1, 2, 3, 5]:
            out.append(call("expr", [1.5, -0.25], ops, backward=bw))
    many = [["add", 0, 0]] + [["add", i, 0] for i in range(1, 12)]
    out.append(call("expr", [0.3], many))
    out.append(call("expr", [0.3, 2.0], [["mul", 0, 1], ["tanh", 2], ["exp", 2]], root=2))
    out.append(call("expr", [0.3, 2.0], [["mul", 0, 1], ["tanh", 2]], root=0))
    out.append(call("expr", [0.3, 2.0], [["mul", 0, 1], ["tanh", 2]], root=-4))
    out.append(call("expr", [0.3, 2.0], [["mul", 0, 1]], backward=-1))
    # a diamond: one node reached along many paths
    diamond = [["mul", 0, 0]]
    for i in range(1, 30):
        diamond += [["tanh", 2 * i - 1 + 0], ["add", 2 * i - 1 + 0, 2 * i]]
    out.append(call("expr", [0.1], diamond))

    # deep chains: Python's build_topo recursion stops at depth 995 under the recorder
    for n in [100, 500, 990, 993, 994, 995, 996, 2000, 10000, 100000]:
        out.append(call("expr", [0.5], [["add_c", -1, 1.0]] * (n - 1)))
    for n in [994, 995]:
        out.append(call("expr", [0.001], [["tanh", -1]] * (n - 1)))
        out.append(call("expr", [0.001], [["tanh", -1]] * (n - 1), backward=0))
    for n in [500, 992, 993, 994, 2000]:
        out.append(call("draw", [0.5], [["add_c", -1, 1.0]] * (n - 1)))
        out.append(call("draw", [0.5], [["add_c", -1, 1.0]] * (n - 1), backward=0))

    # leaves, indices and arguments that are not what the function expects
    for leaf in [10**308, 10**309, -(10**400), 2**1024 - 2**970, 2**1024 - 2**971 - 1, True,
                 None, "1.5", [1.0], {}, "Infinity", "INF", 1e-400]:
        out.append(call("expr", [leaf], [["add", 0, 0]]))
    bad_ops: list[Any] = [
        [["add", 0, 5]], [["add", 0, -2]], [["add", 0, -1]], [["add", 0.0, 0]],
        [["add", True, 0]], [["add", "0", 0]], [["nope", 0]], [["add", 0]],
        [["add", 0, 0, 0]], [[]], ["add"], [[1, 0, 0]], [["tanh"]],
        [["add", 0, 10**30]], [["relu", None]],
    ]
    for ops in bad_ops:
        out.append(call("expr", [1.0], ops))
    out += [call("expr", [1.0], "add"), call("expr", "x", []), call("expr", [], []),
            call("expr", [1.0], [], root=1), call("expr", [1.0], [], backward="2"),
            call("expr", [1.0], [], backward=2.0), call("expr", [1.0], [], extra=1),
            call("expr", [1.0]), call("expr", [1.0], [], 1, -1, 7),
            call("expr", [1.0], [], 1, root=-1, backward=1), call("expr", [1.0], [], root=None),
            call("expr", [1.0, 2.0], [["add", 0, 1]], root=True)]
    out += [{"fn": "expr", "args": [[1.0], []]}, {"fn": "expr", "kwargs": {"leaves": [1.0],
                                                                            "ops": []}}]

    # networks: odd shapes, seeds and inputs
    for nin, nouts in [(0, [1]), (-2, [2]), (3, []), (3, [0]), (3, [1, 3]), (3, [1, 0]),
                       (3, [3, 1, 2]), (2, [2, 1]), (2, [0, 2]), (2, [-1, 2]), (1, [1, 1])]:
        for bw in [False, True]:
            out.append(call("mlp_forward", 5, nin, nouts, [0.5, -1.0, 2.0], backward=bw))
    for x in [[], [1.0], [1.0, 2.0, 3.0, 4.0], ["a"], [True], [INF], [NAN], [1e300]]:
        out.append(call("mlp_forward", 5, 3, [2, 1], x, backward=True))
    for params in [[], [0.0] * 3, [0.1] * 100, ["x"], "x", [10**400], [INF], None]:
        out.append(call("mlp_forward", 5, 2, [2, 1], [1.0, 2.0], params=params, backward=True))
    for seed in [0, -1, 1, 2**32 - 1, 2**32, 2**64 + 5, -(2**64), 2**100, 2**128 + 3, True,
                 1.0, "1", None]:
        out.append(call("neuron", seed, 3, [1.0, 2.0, 3.0]))
        out.append(call("mlp_forward", seed, 2, [3, 1], [0.5, 0.25]))
    for flag in [0, 1, "", "x", [], [0], None, 0.0, NAN]:
        out.append(call("neuron", 3, 2, [1.0, -1.0], as_values=flag))
    for nin, nout in [(2, 0), (2, 1), (2, 2), (0, 3), (-1, 2), (2, -1), (2.0, 2), (2, None)]:
        out.append(call("layer", 9, nin, nout, [1.0, 2.0]))
    out += [call("neuron", 3, 2, [400.0, 0.0]), call("neuron", 3, 2, [1e300, 1e300]),
            call("layer", 3, 2, 2, [800.0, -800.0]), call("neuron", 3, 2, "ab"),
            call("neuron", 3, None, [1.0])]

    # training corner cases
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5]]
    ys = [1.0, -1.0]
    out += [
        call("mlp_train", 1, 3, [2, 1], [], [], 2),
        call("mlp_train", 1, 3, [2, 1], [], [], 2, loss="svm"),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 0),
        call("mlp_train", 1, 3, [2, 1], xs, ys, -3),
        call("mlp_train", 1, 3, [2, 1], xs, [1.0], 3),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 3, lr=None),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 0, lr="x", loss="svm"),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 2, lr="x", loss="svm"),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 3, loss="mae"),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 3, loss=None),
        call("mlp_train", 1, 3, [2, 2], xs, ys, 3),
        call("mlp_train", 1, 3, [2, 2], xs, ys, 3, loss="svm"),
        call("mlp_train", 1, 3, [], xs, ys, 3),
        call("mlp_train", 1, 3, [], xs, ys, 3, loss="svm"),
        call("mlp_train", 1, 3, [2, 1], xs, [1e200, 1.0], 3),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 4, zero_grad=False),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 4, loss="svm", zero_grad=False, lr=0.5),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 4, loss="svm", alpha=0.0),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 4, loss="svm", alpha=NAN),
        call("mlp_train", 1, 3, [0], xs, ys, 2, loss="svm"),
        call("mlp_train", 1, 0, [1], xs, ys, 2, loss="svm"),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 3, lr=NAN),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 3, lr=1e10),
        call("mlp_train", 1, 3, [2, 1], "x", ys, 3),
        call("mlp_train", 1, 3, [2, 1], ["x"], ys, 3),
        call("mlp_train", 1, 3, [2, 1], xs, ys, 30, lr=1.0, loss="svm"),
        call("mlp_train", 1, 3, [2, 1], [[1.0, "a", 0.0], [1.0, 1.0, 1.0]], ys, 1, loss="svm"),
        call("mlp_train", 1, 3, [1, 2], [[1.0, 2.0, 0.0], [1.0, "a", 1.0]], ys, 1, loss="svm"),
        call("mlp_train", 1, 3, [1, 2], [[1.0, 2.0, 0.0], [1.0, "a", 1.0]], ys, 1),
    ]

    # labels that DOT has to quote, and op names with every kind of exponent
    labels = ['say "hi"', 'back\\slash', 'q\\"q', 'q\\\\"q', "node", "<b>", "x:y", "a\nb",
              "é中", "{ }", "|", "", "٣٣"]
    for text in labels:
        out.append(call("draw", [1.5, -2.0], [["mul", 0, 1]], labels=[text, text]))
    out.append(call("draw", [1.5], [["mul", 0, 0]], labels=[1]))
    out.append(call("draw", [1.5, 2.0], [["mul", 0, 1]], labels=["only one"]))
    out.append(call("draw", [1.5], [["mul", 0, 0]], labels="ab"))
    for e in [2, -1, 0.5, 1e-5, 1e16, 2**64, -(10**20), 1.0, NAN, INF, 3.5e-7]:
        out.append(call("draw", [1.5], [["pow", 0, e]]))
        out.append(call("expr", [1.5], [["pow", 0, e], ["tanh", 1]]))
    out.append(call("draw", [1e300, NAN], [["mul", 0, 1], ["add", 0, 0], ["exp", 1]]))
    out.append(call("draw", [0.5], [], backward=0))
    out.append(call("draw", [1e20, -1e-20], [["mul", 0, 1]]))
    return out + after_mutation()


def after_mutation() -> list[dict[str, Any]]:
    """Calls added after the first mutation run (LOG.md), each aimed at a survivor. They
    are recorded from the original like every other call and come last on the tape, so
    the calls before them are unchanged. The second group was added after the second run.

    relu's int 0 and 0**0 make the int 1; its own backward() then raises
    ZeroDivisionError (0 * 0**-1), so these graphs are read with backward=0.
    """
    one = [["relu", 0], ["pow", 1, 0]]  # node 2 is the int 1
    out: list[dict[str, Any]] = []

    def ints(ops: list[list[Any]]) -> dict[str, Any]:
        return call("expr", [-1.0], one + ops, backward=0)

    out += [
        ints([["add", 2, 2], ["pow", 3, 31], ["add", 4, 4]]),            # a carry out of a limb
        ints([["add", 2, 2], ["pow", 3, 64], ["add", 4, 2]]),            # different lengths
        ints([["add", 2, 2], ["pow", 3, 64], ["neg", 4], ["add", 5, 2]]),  # a borrow
        ints([["add", 2, 2], ["pow", 3, 64], ["neg", 2], ["add", 4, 5]]),
        ints([["add", 2, 2], ["pow", 3, 33], ["add", 4, 2], ["mul", 5, 5]]),  # carries in *
        ints([["add", 2, 2], ["pow", 3, 32], ["neg", 2], ["add", 4, 5], ["mul", 6, 6]]),
        ints([["add", 2, 2], ["pow", 3, 14283]]),  # repr of an int of 4,300 digits
        ints([["add", 2, 2], ["pow", 3, 14287]]),  # 4,301 digits: repr raises ValueError
        ints([["neg", 2], ["pow", 3, 10**30 + 3]]),  # parity of a huge exponent's last digit
        ints([["neg", 2], ["pow", 3, 10**30 + 2]]),
        ints([["neg", 2], ["pow", 3, 10**30 + 5]]),
        ints([["neg", 2], ["pow", 3, 10**30 + 8]]),
    ]
    out.append(call("expr", [-1.0], [["pow", 0, int("1" * 30)]]))  # e - 1 of a huge int
    out.append(call("expr", [-1.0], [["pow", 0, -int("9" * 30)]]))
    for flag in [{}, {"k": 1}]:
        out.append(call("neuron", 3, 2, [1.0, -1.0], as_values=flag))
    out.append(call("mlp_train", 1, 2, [1], [[1.0, 2.0], [0.5, -0.5]], [0.0, 1.0], 2,
                    loss="svm"))
    out.append(call("draw", [1.5, 2.0], [["mul", 0, 1]], labels=["\U00010348", "x"]))
    # added after the second mutation run
    p64 = [["add", 2, 2], ["pow", 3, 64]]  # node 4 is 2**64
    out += [
        ints(p64 + [["add", 2, 4]]),                                  # the shorter on the left
        ints(p64 + [["neg", 2], ["add", 4, 5], ["add", 6, 2]]),       # (2**64 - 1) + 1
        ints(p64 + [["pow", 3, 32], ["add", 4, 5], ["neg", 5], ["add", 6, 7]]),  # a zero limb
        ints(p64 + [["neg", 2], ["add", 4, 5], ["mul", 6, 6], ["mul", 7, 7]]),   # long carries
        ints([["add", 2, 2], ["pow", 3, 96], ["neg", 2], ["add", 4, 5], ["mul", 6, 6]]),
    ]
    rows = [[1.0, 2.0], [0.5, -0.5], [-1.0, 1.5], [2.0, 0.1], [-0.3, -2.0], [0.0, 1.0]]
    out.append(call("mlp_train", 1, 2, [1], rows, [0.0] * 6, 2, loss="svm"))
    out.append(call("mlp_train", 4, 2, [2, 1], rows, [0.0, 1.0, 0.0, -1.0, 0.0, 1.0], 2,
                    loss="svm"))
    out.append(call("draw", [1.5, 2.0], [["mul", 0, 1]], labels=["\U0001D11E", "\U0010FFFD"]))
    # added after the third mutation run: the wrapper's network limit at its edge
    out += [
        # exactly 1,000,000 parameters: built, then the input "x" raises TypeError (so the
        # answer stays small instead of listing a million parameters)
        call("mlp_forward", 3, 999, [1000], "x"),
        call("layer", 3, 999, 1000, "x"),
        call("mlp_forward", 3, 100, [9901], [0.5]),           # 1,000,001 = 101 * 9901
        call("layer", 3, 100, 9901, [0.5]),
        call("mlp_forward", 3, 999999, [-1, 2], [0.5]),       # a negative layer counts as 0
    ]
    return out


def main() -> int:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        for c in plan():
            f.write(json.dumps(c) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
