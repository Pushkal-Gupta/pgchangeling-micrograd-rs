//! The replay protocol: the functions of `fuzz/micrograd_calls.py`, answered by the port.
//!
//! A request is `{"fn": "micrograd_calls:<name>", "args": [...], "kwargs": {...}}`; the
//! answer is `{"result": ...}`, `{"error": "<Python exception type>"}` or
//! `{"unsupported": true}`. Each function follows the Python wrapper step by step, so an
//! input that is wrong in two ways fails on the same check first.

use crate::json::{self, Json};
use crate::nn::{Input, Output, MLP};
use crate::pyfloat;
use crate::pyrandom::PyRandom;
use crate::number::Number;
use crate::value::{Exponent, Value, PYTHON_TOPO_DEPTH};
use crate::{viz, Error};

/// A Python exception type name.
type Fail = &'static str;

impl From<Error> for Fail {
    fn from(e: Error) -> Fail {
        e.python_name()
    }
}

// --- the shared rules -------------------------------------------------------------------

/// `_num`: a JSON number (not a boolean) or "inf", "-inf", "nan", as `float(x)`.
fn num(x: &Json) -> Result<f64, Fail> {
    match x {
        Json::Float(f) => Ok(*f),
        Json::Int(digits) => {
            let f: f64 = digits.parse().map_err(|_| "OverflowError")?;
            if f.is_infinite() {
                Err("OverflowError")
            } else {
                Ok(f)
            }
        }
        Json::Str(s) => match s.as_str() {
            "inf" => Ok(f64::INFINITY),
            "-inf" => Ok(f64::NEG_INFINITY),
            "nan" => Ok(f64::NAN),
            _ => Err("TypeError"),
        },
        _ => Err("TypeError"),
    }
}

/// `_int`: a JSON integer (not a boolean). Integers past i64 are given as i128 when they
/// fit; any larger one is refused as unsupported by the caller.
fn int(x: &Json) -> Result<i128, Fail> {
    match x {
        Json::Int(d) => d.parse::<i128>().map_err(|_| "Unsupported"),
        _ => Err("TypeError"),
    }
}

fn list(x: &Json) -> Result<&[Json], Fail> {
    match x {
        Json::Arr(xs) => Ok(xs),
        _ => Err("TypeError"),
    }
}

/// Python's `bool(x)` of a JSON value.
fn truthy(x: &Json) -> bool {
    match x {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Int(d) => d != "0",
        Json::Float(f) => *f != 0.0,
        Json::Str(s) => !s.is_empty(),
        Json::Arr(xs) => !xs.is_empty(),
        Json::Obj(kv) => !kv.is_empty(),
    }
}

/// `_out` of a node's data: an int as its digits, a float as `out` writes it.
fn number(n: &Number) -> Json {
    match n {
        Number::Int(i) => Json::Int(i.to_decimal()),
        Number::Float(x) => out(*x),
    }
}

/// `_out`: a float as a JSON number, or "inf", "-inf", "nan".
fn out(x: f64) -> Json {
    if x.is_nan() {
        Json::Str("nan".into())
    } else if x.is_infinite() {
        Json::Str(if x > 0.0 { "inf" } else { "-inf" }.into())
    } else {
        Json::Float(x)
    }
}

fn outs(vs: &[Value], f: impl Fn(&Value) -> f64) -> Json {
    Json::Arr(vs.iter().map(|v| out(f(v))).collect())
}

/// `random.seed(_int(seed))`.
fn seeded(seed: &Json) -> Result<PyRandom, Fail> {
    match seed {
        Json::Int(d) => PyRandom::from_decimal(d).ok_or("TypeError"),
        _ => Err("TypeError"),
    }
}

/// `_count`: an integer of at most 1,000,000 (`ValueError` above it); a negative one
/// counts as empty in `range()`.
fn count(x: &Json) -> Result<i64, Fail> {
    match x {
        Json::Int(d) => match d.parse::<i64>() {
            Ok(v) if v > 1_000_000 => Err("ValueError"),
            Ok(v) => Ok(v),
            Err(_) if d.starts_with('-') => Ok(-1),
            Err(_) => Err("ValueError"),
        },
        _ => Err("TypeError"),
    }
}

/// `_network`: `ValueError` for more than 1,000,000 layers or parameters.
fn network(nin: i64, nouts: &[i64]) -> Result<(), Fail> {
    if nouts.len() > 1_000_000 {
        return Err("ValueError");
    }
    let mut sizes = vec![nin.max(0)];
    sizes.extend(nouts.iter().map(|n| (*n).max(0)));
    let params: i128 = sizes.windows(2).map(|w| (i128::from(w[0]) + 1) * i128::from(w[1])).sum();
    if params > 1_000_000 {
        return Err("ValueError");
    }
    Ok(())
}

/// `nodes[_int(i)]`, with Python's negative indexing.
fn index<'a>(nodes: &'a [Value], i: &Json) -> Result<&'a Value, Fail> {
    let i = match int(i) {
        Err("Unsupported") => return Err("IndexError"), // past any index-sized integer
        other => other?,
    };
    let n = nodes.len() as i128;
    let j = if i < 0 { i + n } else { i };
    if j < 0 || j >= n {
        return Err("IndexError");
    }
    Ok(&nodes[j as usize])
}

/// `_exponent`, then `__pow__`'s `assert isinstance(otherVar, (int, float))`.
fn exponent(x: &Json) -> Result<Exponent, Fail> {
    match x {
        Json::Bool(_) => Err("TypeError"),
        Json::Int(d) => Ok(Exponent::from_int_text(d)),
        Json::Float(f) => Ok(Exponent::Float(*f)),
        Json::Str(s) => match s.as_str() {
            "inf" => Ok(Exponent::Float(f64::INFINITY)),
            "-inf" => Ok(Exponent::Float(f64::NEG_INFINITY)),
            "nan" => Ok(Exponent::Float(f64::NAN)),
            _ => Err("AssertionError"),
        },
        _ => Err("AssertionError"),
    }
}

fn arity(name: &str) -> Option<usize> {
    Some(match name {
        "add" | "add_c" | "radd_c" | "sub" | "sub_c" | "rsub_c" | "mul" | "mul_c" | "rmul_c"
        | "div" | "div_c" | "rdiv_c" | "pow" => 2,
        "neg" | "tanh" | "relu" | "exp" => 1,
        _ => return None,
    })
}

/// `_apply`: one op on the node list.
fn apply(nodes: &[Value], op: &[Json]) -> Result<Value, Fail> {
    let name = match op.first() {
        Some(Json::Str(s)) => s.as_str(),
        _ => return Err("ValueError"),
    };
    let want = arity(name).ok_or("ValueError")?;
    let a = &op[1..];
    if a.len() != want {
        return Err("ValueError");
    }
    let node = |j: &Json| index(nodes, j);
    let x = || node(&a[0]);
    Ok(match name {
        "add" => x()?.try_add(node(&a[1])?)?,
        "add_c" => x()?.try_add(num(&a[1])?)?,
        "radd_c" => {
            let c = num(&a[0])?;
            node(&a[1])?.try_radd(c)?
        }
        "sub" => x()?.try_sub(node(&a[1])?)?,
        "sub_c" => x()?.try_sub(num(&a[1])?)?,
        "rsub_c" => {
            let c = num(&a[0])?;
            node(&a[1])?.try_rsub(c)?
        }
        "mul" => x()?.try_mul(node(&a[1])?)?,
        "mul_c" => x()?.try_mul(num(&a[1])?)?,
        "rmul_c" => {
            let c = num(&a[0])?;
            node(&a[1])?.try_rmul(c)?
        }
        "div" => x()?.try_div(node(&a[1])?)?,
        "div_c" => x()?.try_div(num(&a[1])?)?,
        "rdiv_c" => {
            let c = num(&a[0])?;
            node(&a[1])?.try_rdiv(c)?
        }
        "pow" => x()?.try_pow(exponent(&a[1])?)?,
        "neg" => x()?.try_neg()?,
        "tanh" => x()?.try_tanh()?,
        "relu" => x()?.relu(),
        _ => x()?.try_exp()?,
    })
}

/// The leaves, ops, root and backward passes shared by `expr` and `draw`.
fn build(
    leaves: &Json,
    labels: Option<&Json>,
    ops: &Json,
    root: &Json,
    backward: &Json,
) -> Result<(Vec<Value>, Value), Fail> {
    let mut nodes = Vec::new();
    for x in list(leaves)? {
        nodes.push(Value::new(num(x)?));
    }
    if let Some(labels) = labels.filter(|l| **l != Json::Null) {
        for (n, text) in nodes.iter().zip(list(labels)?) {
            match text {
                Json::Str(s) => n.set_label(s),
                _ => return Err("TypeError"),
            }
        }
    }
    for op in list(ops)? {
        let v = apply(&nodes, list(op)?)?;
        nodes.push(v);
    }
    let top = index(&nodes, root)?.clone();
    for _ in 0..count(backward)?.max(0) {
        top.try_backward_limited(Some(PYTHON_TOPO_DEPTH))?;
    }
    Ok((nodes, top))
}

// --- the functions ------------------------------------------------------------------------

fn expr(a: &[Json]) -> Result<Json, Fail> {
    let (nodes, top) = build(&a[0], None, &a[1], &a[3], &a[2])?;
    let repr = top.python_repr().ok_or("ValueError")?;
    Ok(Json::obj(vec![
        ("data", Json::Arr(nodes.iter().map(|n| number(&n.number())).collect())),
        ("grad", outs(&nodes, Value::grad)),
        ("op", Json::Arr(nodes.iter().map(|n| Json::Str(n.op())).collect())),
        (
            "prev",
            Json::Arr(nodes.iter().map(|n| Json::Int(n.children().len().to_string())).collect()),
        ),
        ("repr", Json::Str(repr)),
    ]))
}

fn inputs(x: &Json, as_values: bool) -> Result<Vec<Input>, Fail> {
    let mut xs = Vec::new();
    for v in list(x)? {
        xs.push(num(v)?);
    }
    Ok(xs
        .into_iter()
        .map(|v| if as_values { Input::Val(Value::new(v)) } else { Input::Num(v) })
        .collect())
}

fn encode(y: &Output) -> Json {
    match y {
        Output::One(v) => number(&v.number()),
        Output::Many(xs) => Json::Arr(
            xs.iter()
                .map(|x| match x {
                    Input::Num(n) => out(*n),
                    Input::Val(v) => number(&v.number()),
                })
                .collect(),
        ),
    }
}

fn neuron(a: &[Json]) -> Result<Json, Fail> {
    let mut rng = seeded(&a[0])?;
    let n = crate::nn::Neuron::new(count(&a[1])?, &mut rng);
    let as_values = truthy(&a[3]);
    let xs = inputs(&a[2], as_values)?;
    let y = n.call(&xs)?;
    y.try_backward_limited(Some(PYTHON_TOPO_DEPTH))?;
    let ps = n.parameters();
    let mut fields = vec![
        ("out", number(&y.number())),
        ("params", outs(&ps, Value::data)),
        ("grads", outs(&ps, Value::grad)),
    ];
    if as_values {
        let g = xs
            .iter()
            .map(|x| match x {
                Input::Val(v) => out(v.grad()),
                Input::Num(_) => unreachable!("inputs are values"),
            })
            .collect();
        fields.push(("x_grads", Json::Arr(g)));
    }
    Ok(Json::obj(fields))
}

fn layer(a: &[Json]) -> Result<Json, Fail> {
    let mut rng = seeded(&a[0])?;
    let nin = count(&a[1])?;
    let nout = count(&a[2])?;
    network(nin, &[nout])?;
    let lay = crate::nn::Layer::new(nin, nout, &mut rng);
    let y = lay.call(&Output::Many(inputs(&a[3], false)?))?;
    Ok(Json::obj(vec![
        ("out", encode(&y)),
        ("params", outs(&lay.parameters(), Value::data)),
    ]))
}

/// `_mlp`: seed, build, then set the parameters from `params` (zip) when given.
fn mlp(seed: &Json, nin: &Json, nouts: &Json, params: Option<&Json>) -> Result<MLP, Fail> {
    let mut rng = seeded(seed)?;
    let nin = count(nin)?;
    let mut sizes = Vec::new();
    for s in list(nouts)? {
        sizes.push(count(s)?);
    }
    network(nin, &sizes)?;
    let m = MLP::new(nin, &sizes, &mut rng);
    if let Some(params) = params.filter(|p| **p != Json::Null) {
        let given = list(params)?;
        for (p, w) in m.parameters().iter().zip(given) {
            p.set_data(num(w)?);
        }
    }
    Ok(m)
}

fn mlp_forward(a: &[Json]) -> Result<Json, Fail> {
    let m = mlp(&a[0], &a[1], &a[2], Some(&a[4]))?;
    let y = m.call(&inputs(&a[3], false)?)?;
    let ps = m.parameters();
    let mut fields = vec![("out", encode(&y)), ("params", outs(&ps, Value::data))];
    if truthy(&a[5]) {
        match &y {
            Output::One(v) => v.try_backward_limited(Some(PYTHON_TOPO_DEPTH))?,
            Output::Many(_) => return Err("AttributeError"), // a list has no backward()
        }
        fields.push(("grads", outs(&ps, Value::grad)));
    }
    Ok(Json::obj(fields))
}

/// Python's `sum(items)`: `0 + items[0] + items[1] + ...`, where `0 + v` is `v + 0`.
/// None for an empty list (the int 0).
fn py_sum(items: &[Value]) -> Option<Value> {
    let mut it = items.iter();
    let first = it.next()?;
    let mut acc = first.try_radd(0i64).expect("adding the int 0 to a float");
    for v in it {
        acc = acc.try_add(v).expect("float plus float");
    }
    Some(acc)
}

fn mlp_train(a: &[Json]) -> Result<Json, Fail> {
    let m = mlp(&a[0], &a[1], &a[2], None)?;
    let mut rows = Vec::new();
    for r in list(&a[3])? {
        rows.push(list(r)?);
    }
    let mut targets = Vec::new();
    for y in list(&a[4])? {
        targets.push(num(y)?);
    }
    let (lr, loss, zero_grad, alpha) = (&a[6], &a[7], truthy(&a[8]), &a[9]);
    let params = m.parameters();
    let mut losses = Vec::new();
    let mut accs = Vec::new();
    match loss.as_str() {
        Some("mse") => {
            let rate = num(lr)?;
            for _ in 0..count(&a[5])?.max(0) {
                let mut ypred = Vec::new();
                for row in &rows {
                    let mut x = Vec::new();
                    for v in *row {
                        x.push(Input::Num(num(v)?));
                    }
                    ypred.push(m.call(&x)?);
                }
                let mut terms = Vec::new();
                for (ygd, yout) in targets.iter().zip(&ypred) {
                    let yout = yout.one().ok_or("TypeError")?; // a list minus a float
                    terms.push((yout - *ygd).try_pow(2)?);
                }
                if zero_grad {
                    m.zero_grad();
                }
                let total = py_sum(&terms).ok_or("AttributeError")?; // 0 has no backward()
                total.try_backward_limited(Some(PYTHON_TOPO_DEPTH))?;
                for p in &params {
                    p.set_data(p.data() + -rate * p.grad());
                }
                losses.push(number(&total.number()));
            }
        }
        Some("svm") => {
            let alpha = num(alpha)?;
            for k in 0..count(&a[5])?.max(0) {
                // Every row becomes Values before the first call, as the notebook does.
                let mut inputs = Vec::new();
                for row in &rows {
                    let mut x = Vec::new();
                    for v in *row {
                        x.push(Input::Val(Value::new(num(v)?)));
                    }
                    inputs.push(x);
                }
                let mut scores = Vec::new();
                for x in &inputs {
                    scores.push(m.call(x)?);
                }
                let mut per = Vec::new();
                for (yi, score) in targets.iter().zip(&scores) {
                    let s = score.one().ok_or("TypeError")?; // a float times a list
                    per.push(s.try_rmul(-*yi)?.try_radd(1i64)?.relu());
                }
                let summed = py_sum(&per).ok_or("ZeroDivisionError")?; // 1.0 / len([])
                let data_loss = &summed * (1.0 / per.len() as f64);
                let squares: Vec<Value> = params.iter().map(|p| p * p).collect();
                let total = match py_sum(&squares) {
                    Some(s) => &data_loss + &(&s * alpha),
                    None => &data_loss + alpha * 0.0, // alpha * int 0 is a float
                };
                let hits = targets
                    .iter()
                    .zip(&scores)
                    .filter(|(yi, s)| (**yi > 0.0) == (s.one().expect("checked").data() > 0.0))
                    .count();
                if zero_grad {
                    m.zero_grad();
                }
                total.try_backward_limited(Some(PYTHON_TOPO_DEPTH))?;
                let rate = if *lr == Json::Null { 1.0 - 0.9 * k as f64 / 100.0 } else { num(lr)? };
                for p in &params {
                    p.set_data(p.data() - rate * p.grad());
                }
                losses.push(number(&total.number()));
                accs.push(out(hits as f64 / per.len() as f64));
            }
        }
        _ => return Err("ValueError"),
    }
    let mut fields = vec![("losses", Json::Arr(losses)), ("params", outs(&params, Value::data))];
    if loss.as_str() == Some("svm") {
        fields.push(("acc", Json::Arr(accs)));
    }
    Ok(Json::obj(fields))
}

/// Each maximal run of ASCII digits equal to a node's id becomes `N`.
fn normalize_ids(line: &str, ids: &std::collections::HashSet<String>) -> String {
    let mut outp = String::with_capacity(line.len());
    let mut run = String::new();
    for ch in line.chars() {
        if ch.is_ascii_digit() {
            run.push(ch);
            continue;
        }
        if !run.is_empty() {
            outp.push_str(if ids.contains(&run) { "N" } else { &run });
            run.clear();
        }
        outp.push(ch);
    }
    if !run.is_empty() {
        outp.push_str(if ids.contains(&run) { "N" } else { &run });
    }
    outp
}

fn draw(a: &[Json]) -> Result<Json, Fail> {
    let (_, top) = build(&a[0], Some(&a[4]), &a[1], &a[3], &a[2])?;
    // draw() -> draw_dot() -> trace() -> build(): one frame more than backward() takes.
    let depth = Some(PYTHON_TOPO_DEPTH - 1);
    let lines = viz::draw_dot_body(&top, depth)?;
    let (nodes, _) = viz::trace_limited(&top, depth)?;
    let ids: std::collections::HashSet<String> = nodes.iter().map(|n| n.id().to_string()).collect();
    let head = vec![Json::Str("digraph {".into()), Json::Str("\tgraph [rankdir=LR]".into())];
    let mut body: Vec<String> = lines.iter().map(|l| normalize_ids(l, &ids)).collect();
    body.sort();
    Ok(Json::obj(vec![
        ("head", Json::Arr(head)),
        ("body", Json::Arr(body.into_iter().map(Json::Str).collect())),
    ]))
}

// --- dispatch -----------------------------------------------------------------------------

type Func = fn(&[Json]) -> Result<Json, Fail>;
/// Parameter names, each with its default as JSON text when it has one.
type Params = &'static [(&'static str, Option<&'static str>)];

/// Each function's parameters, with the default of each optional one as JSON.
fn signature(name: &str) -> Option<(Func, Params)> {
    Some(match name {
        "expr" => (expr, &[("leaves", None), ("ops", None), ("backward", Some("1")), ("root", Some("-1"))]),
        "neuron" => (neuron, &[("seed", None), ("nin", None), ("x", None), ("as_values", Some("false"))]),
        "layer" => (layer, &[("seed", None), ("nin", None), ("nout", None), ("x", None)]),
        "mlp_forward" => (
            mlp_forward,
            &[("seed", None), ("nin", None), ("nouts", None), ("x", None), ("params", Some("null")), ("backward", Some("false"))],
        ),
        "mlp_train" => (
            mlp_train,
            &[
                ("seed", None), ("nin", None), ("nouts", None), ("xs", None), ("ys", None), ("steps", None),
                ("lr", Some("0.05")), ("loss", Some("\"mse\"")), ("zero_grad", Some("true")), ("alpha", Some("0.0001")),
            ],
        ),
        "draw" => (
            draw,
            &[("leaves", None), ("ops", None), ("backward", Some("1")), ("root", Some("-1")), ("labels", Some("null"))],
        ),
        _ => return None,
    })
}

/// Python's argument binding: positional, then keywords; `TypeError` for too many, an
/// unknown or repeated keyword, or a missing required argument.
fn bind(
    params: &[(&str, Option<&str>)],
    args: &[Json],
    kwargs: &[(String, Json)],
) -> Result<Vec<Json>, Fail> {
    if args.len() > params.len() {
        return Err("TypeError");
    }
    let mut slots: Vec<Option<Json>> = vec![None; params.len()];
    for (i, a) in args.iter().enumerate() {
        slots[i] = Some(a.clone());
    }
    for (k, v) in kwargs {
        let i = params.iter().position(|(n, _)| n == k).ok_or("TypeError")?;
        if slots[i].is_some() {
            return Err("TypeError");
        }
        slots[i] = Some(v.clone());
    }
    let mut out = Vec::with_capacity(params.len());
    for (slot, (_, default)) in slots.into_iter().zip(params) {
        match (slot, default) {
            (Some(v), _) => out.push(v),
            (None, Some(d)) => out.push(json::parse(d).ok().expect("default is JSON")),
            (None, None) => return Err("TypeError"),
        }
    }
    Ok(out)
}

/// The answer to one request.
pub fn answer(call: &Json) -> Json {
    let unsupported = || Json::obj(vec![("unsupported", Json::Bool(true))]);
    let Some(name) = call.get("fn").and_then(Json::as_str) else {
        return unsupported();
    };
    let Some((func, params)) = name.strip_prefix("micrograd_calls:").and_then(signature) else {
        return unsupported();
    };
    let args = match call.get("args") {
        Some(Json::Arr(a)) => a.as_slice(),
        None => &[],
        _ => return unsupported(),
    };
    let kwargs = match call.get("kwargs") {
        Some(Json::Obj(kv)) => kv.as_slice(),
        None => &[],
        _ => return unsupported(),
    };
    let result = bind(params, args, kwargs).and_then(|bound| func(&bound));
    match result {
        Ok(v) => Json::obj(vec![("result", v)]),
        Err("Unsupported") => unsupported(),
        Err(e) => Json::obj(vec![("error", Json::Str(e.into()))]),
    }
}

/// The answer to one request line, as one line.
#[must_use]
pub fn answer_line(line: &str) -> String {
    match json::parse(line) {
        Ok(call) => answer(&call).to_string(),
        Err(_) => Json::obj(vec![("unsupported", Json::Bool(true))]).to_string(),
    }
}

/// `repr()` of a float, re-exported for callers that print values as Python does.
#[must_use]
pub fn python_repr(x: f64) -> String {
    pyfloat::repr(x)
}
