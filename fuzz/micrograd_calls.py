"""The calls the tapes record: micrograd's Value, Neuron, Layer, MLP and draw_dot, as JSON.

micrograd works with objects (a graph of Value nodes), and a tape holds JSON, so each
function here builds the objects from plain values, runs the original code and returns
what it computed as plain values. The recorder wraps these functions; the port's adapter
answers the same names with the same rules.

The original is imported from the directory named by the MICROGRAD_SRC environment
variable (a checkout of github.com/Pushkal-Gupta/micrograd at a0e1b7a), or from
qa/work/micrograd when it is not set.

Rules shared by every function (the port's adapter follows them too):

- A number for a leaf, an input or a constant is a JSON number (not true or false) or one
  of the strings "inf", "-inf" and "nan"; it is passed to micrograd as float(x), so a JSON
  integer too large for a float raises OverflowError, as float() does. Anything else
  raises TypeError here, before micrograd sees it.
- A pow exponent is passed as given (a Python int stays an int), except that "inf",
  "-inf" and "nan" become floats and true or false raise TypeError here (a Python bool is
  an int, with no counterpart in the port). A string, null, list or object reaches
  micrograd's own `assert isinstance(otherVar, (int, float))`.
- A float in a result is a JSON number when finite and "inf", "-inf" or "nan" otherwise.
  An int in a result (relu of a negative number gives the int 0) stays an int.
- A negative number raised to a fractional power gives a Python complex number. The tapes
  hold no complex numbers: as soon as an op makes one, the call raises ComplexValue.
- An index into the node list is a JSON integer (not true or false), negative counting
  from the end as in Python; anything else raises TypeError here.
- A count or size (backward, steps, nin, nout and each entry of nouts) is a JSON integer
  of at most 1,000,000; a larger one raises ValueError here, before micrograd runs. The
  original would loop or allocate until memory runs out (MLP(2**63, ...) builds 2**63
  weights), so no answer could be recorded. Negative counts pass through (range() of a
  negative number is empty). For the same reason a network with more than 1,000,000
  layers or parameters raises ValueError here, before it is built.
"""

from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path
from typing import Any

# The original: MICROGRAD_SRC, else the checkout verify.sh makes in qa/work/micrograd.
_SRC = os.environ.get("MICROGRAD_SRC") or str(Path(__file__).resolve().parent.parent / "qa"
                                               / "work" / "micrograd")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from Code import neuralNet  # noqa: E402
from Code.valueClass import Value  # noqa: E402

FUNCTIONS = ["expr", "neuron", "layer", "mlp_forward", "mlp_train", "draw"]

_SPECIAL = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}


class ComplexValue(ArithmeticError):
    """An op produced a complex number, which JSON (and the port) cannot carry."""


def _num(x: Any) -> float:
    if isinstance(x, bool):
        raise TypeError("true and false are not numbers here")
    if isinstance(x, str):
        if x in _SPECIAL:
            return _SPECIAL[x]
        raise TypeError(f"not a number: {x!r}")
    if isinstance(x, int | float):
        return float(x)
    raise TypeError(f"not a number: {x!r}")


def _exponent(x: Any) -> Any:
    if isinstance(x, bool):
        raise TypeError("true and false are not exponents here")
    if isinstance(x, str) and x in _SPECIAL:
        return _SPECIAL[x]
    return x


def _int(x: Any) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"not an integer: {x!r}")
    return x


MAX_COUNT = 1_000_000


def _count(x: Any) -> int:
    n = _int(x)
    if n > MAX_COUNT:
        raise ValueError(f"a count above {MAX_COUNT} would not finish: {n}")
    return n


def _network(nin: int, nouts: list[int]) -> None:
    """ValueError for a network too large to build: more than MAX_COUNT layers or
    parameters (each neuron has a weight per input and a bias)."""
    if len(nouts) > MAX_COUNT:
        raise ValueError(f"more than {MAX_COUNT} layers")
    sizes = [max(n, 0) for n in [nin, *nouts]]
    params = sum((sizes[i] + 1) * sizes[i + 1] for i in range(len(nouts)))
    if params > MAX_COUNT:
        raise ValueError(f"more than {MAX_COUNT} parameters")


def _out(x: Any) -> Any:
    if isinstance(x, complex):
        raise ComplexValue(repr(x))
    if isinstance(x, float) and not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    return x


def _list(x: Any) -> list[Any]:
    if not isinstance(x, list):
        raise TypeError(f"not a list: {x!r}")
    return x


_ARITY = {
    "add": 2, "add_c": 2, "radd_c": 2,
    "sub": 2, "sub_c": 2, "rsub_c": 2,
    "mul": 2, "mul_c": 2, "rmul_c": 2,
    "div": 2, "div_c": 2, "rdiv_c": 2,
    "pow": 2, "neg": 1, "tanh": 1, "relu": 1, "exp": 1,
}


def _apply(nodes: list[Value], op: list[Any]) -> Value:
    if not op or not isinstance(op[0], str) or op[0] not in _ARITY:
        raise ValueError(f"unknown op: {op!r}")
    name, args = op[0], op[1:]
    if len(args) != _ARITY[name]:
        raise ValueError(f"{name} takes {_ARITY[name]} argument(s)")

    def node(i: Any) -> Value:
        return nodes[_int(i)]

    if name == "add":
        return node(args[0]) + node(args[1])
    if name == "add_c":
        return node(args[0]) + _num(args[1])
    if name == "radd_c":
        return _num(args[0]) + node(args[1])
    if name == "sub":
        return node(args[0]) - node(args[1])
    if name == "sub_c":
        return node(args[0]) - _num(args[1])
    if name == "rsub_c":
        return _num(args[0]) - node(args[1])
    if name == "mul":
        return node(args[0]) * node(args[1])
    if name == "mul_c":
        return node(args[0]) * _num(args[1])
    if name == "rmul_c":
        return _num(args[0]) * node(args[1])
    if name == "div":
        return node(args[0]) / node(args[1])
    if name == "div_c":
        return node(args[0]) / _num(args[1])
    if name == "rdiv_c":
        return _num(args[0]) / node(args[1])
    if name == "pow":
        return node(args[0]) ** _exponent(args[1])
    if name == "neg":
        return -node(args[0])
    if name == "tanh":
        return node(args[0]).tanh()
    if name == "relu":
        return node(args[0]).relu()
    return node(args[0]).exp()


def expr(leaves: Any, ops: Any, backward: Any = 1, root: Any = -1) -> dict[str, Any]:
    """Build a graph: one leaf Value per number, then one node per op, each op naming
    earlier nodes by index. Call backward() on nodes[root] `backward` times. Return every
    node's data, grad, _op and len(_prev), in creation order, and repr(nodes[root])."""
    nodes = [Value(_num(x)) for x in _list(leaves)]
    for op in _list(ops):
        out = _apply(nodes, _list(op))
        if isinstance(out.data, complex):
            raise ComplexValue(repr(out.data))
        nodes.append(out)
    top = nodes[_int(root)]
    for _ in range(_count(backward)):
        top.backward()
    return {
        "data": [_out(n.data) for n in nodes],
        "grad": [_out(n.grad) for n in nodes],
        "op": [n._op for n in nodes],
        "prev": [len(n._prev) for n in nodes],
        "repr": repr(top),
    }


def _inputs(x: Any, as_values: bool) -> list[Any]:
    xs = [_num(v) for v in _list(x)]
    return [Value(v) for v in xs] if as_values else xs


def _encode(y: Any) -> Any:
    if isinstance(y, Value):
        return _out(y.data)
    if isinstance(y, list):
        return [_encode(v) for v in y]
    return _out(y)


def neuron(seed: Any, nin: Any, x: Any, as_values: Any = False) -> dict[str, Any]:
    """random.seed(seed); Neuron(nin) called on x; backward() from its output. Returns the
    output, the parameters' data and grads, and the inputs' grads when they are Values."""
    random.seed(_int(seed))
    n = neuralNet.Neuron(_count(nin))
    xs = _inputs(x, bool(as_values))
    y = n(xs)
    y.backward()
    out: dict[str, Any] = {
        "out": _out(y.data),
        "params": [_out(p.data) for p in n.parameters()],
        "grads": [_out(p.grad) for p in n.parameters()],
    }
    if as_values:
        out["x_grads"] = [_out(v.grad) for v in xs]
    return out


def layer(seed: Any, nin: Any, nout: Any, x: Any) -> dict[str, Any]:
    """random.seed(seed); Layer(nin, nout) called on x. A layer of one neuron returns a
    Value, any other a list; `out` is a number or a list accordingly."""
    random.seed(_int(seed))
    nin_n, nout_n = _count(nin), _count(nout)
    _network(nin_n, [nout_n])
    lay = neuralNet.Layer(nin_n, nout_n)
    y = lay(_inputs(x, False))
    return {"out": _encode(y), "params": [_out(p.data) for p in lay.parameters()]}


def _mlp(seed: Any, nin: Any, nouts: Any, params: Any) -> neuralNet.MLP:
    random.seed(_int(seed))
    nin_n = _count(nin)
    sizes = [_count(s) for s in _list(nouts)]
    _network(nin_n, sizes)
    m = neuralNet.MLP(nin_n, sizes)
    if params is not None:
        for p, w in zip(m.parameters(), _list(params)):
            p.data = _num(w)
    return m


def mlp_forward(seed: Any, nin: Any, nouts: Any, x: Any, params: Any = None,
                backward: Any = False) -> dict[str, Any]:
    """random.seed(seed); MLP(nin, nouts); the parameters set to `params` in order when
    given (zip: extra numbers are ignored, missing ones keep their random value); the MLP
    called on x. With `backward`, out.backward() runs and the grads are returned."""
    m = _mlp(seed, nin, nouts, params)
    y = m(_inputs(x, False))
    result: dict[str, Any] = {"out": _encode(y),
                              "params": [_out(p.data) for p in m.parameters()]}
    if backward:
        y.backward()
        result["grads"] = [_out(p.grad) for p in m.parameters()]
    return result


def mlp_train(seed: Any, nin: Any, nouts: Any, xs: Any, ys: Any, steps: Any,
              lr: Any = 0.05, loss: Any = "mse", zero_grad: Any = True,
              alpha: Any = 1e-4) -> dict[str, Any]:
    """Training loops from the notebooks, on MLP(nin, nouts) after random.seed(seed).

    loss "mse" (micrograd_advanced.ipynb): loss = sum((yout - ygd)**2 for ygd, yout in
    zip(ys, ypred)); zero the grads (when zero_grad), loss.backward(); p.data += -lr * p.grad.

    loss "svm" (demo.ipynb): inputs as Values; losses = [(1 + -yi*scorei).relu() ...];
    data_loss = sum(losses) * (1.0 / len(losses)); reg_loss = alpha * sum(p*p ...);
    total = data_loss + reg_loss; model.zero_grad() (when zero_grad); total.backward();
    p.data -= learning_rate * p.grad, with learning_rate = 1.0 - 0.9*k/100 when lr is
    null (the notebook's schedule) and lr otherwise. Accuracy as in the notebook.
    """
    m = _mlp(seed, nin, nouts, None)
    rows = [_list(r) for r in _list(xs)]
    targets = [_num(y) for y in _list(ys)]
    losses: list[Any] = []
    accs: list[Any] = []
    if loss == "mse":
        rate = _num(lr)
        for _ in range(_count(steps)):
            ypred = [m([_num(v) for v in row]) for row in rows]
            total = sum((yout - ygd) ** 2 for ygd, yout in zip(targets, ypred))
            if zero_grad:
                m.zero_grad()
            total.backward()
            for p in m.parameters():
                p.data += -rate * p.grad
            losses.append(_out(total.data))
    elif loss == "svm":
        a = _num(alpha)
        for k in range(_count(steps)):
            inputs = [[Value(_num(v)) for v in row] for row in rows]
            scores = list(map(m, inputs))
            per = [(1 + -yi * scorei).relu() for yi, scorei in zip(targets, scores)]
            data_loss = sum(per) * (1.0 / len(per))
            reg_loss = a * sum(p * p for p in m.parameters())
            total = data_loss + reg_loss
            accuracy = [(yi > 0) == (scorei.data > 0) for yi, scorei in zip(targets, scores)]
            if zero_grad:
                m.zero_grad()
            total.backward()
            rate = 1.0 - 0.9 * k / 100 if lr is None else _num(lr)
            for p in m.parameters():
                p.data -= rate * p.grad
            losses.append(_out(total.data))
            accs.append(_out(sum(accuracy) / len(accuracy)))
    else:
        raise ValueError(f"unknown loss: {loss!r}")
    result: dict[str, Any] = {"losses": losses,
                              "params": [_out(p.data) for p in m.parameters()]}
    if loss == "svm":
        result["acc"] = accs
    return result


def draw(leaves: Any, ops: Any, backward: Any = 1, root: Any = -1,
         labels: Any = None) -> dict[str, Any]:
    """draw_dot() of a graph built as in expr(), with leaf labels when given. The DOT
    source names nodes by id(), which differs every run, so each number in a line that is
    the id() of a node in the graph is replaced with N, and the body lines are sorted."""
    import re

    from Visualize.visualizeGraph import draw_dot, trace

    nodes = [Value(_num(x)) for x in _list(leaves)]
    if labels is not None:
        for n, text in zip(nodes, _list(labels)):
            if not isinstance(text, str):
                raise TypeError("a label is a string")
            n.label = text
    for op in _list(ops):
        out = _apply(nodes, _list(op))
        if isinstance(out.data, complex):
            raise ComplexValue(repr(out.data))
        nodes.append(out)
    top = nodes[_int(root)]
    for _ in range(_count(backward)):
        top.backward()
    dot = draw_dot(top)
    ids = {str(id(n)) for n in trace(top)[0]}
    body = sorted(re.sub(r"\d+", lambda m: "N" if m.group() in ids else m.group(), line)
                  for line in dot.body)
    return {"head": dot.source.split("\n", 2)[:2], "body": body}
