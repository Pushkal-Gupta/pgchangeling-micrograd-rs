//! The port on the workloads of bench/bench.py: `cargo run --release --example bench`.

// Counts become floats as in Python's `1.0 / len(losses)`; the counts are small.
#![allow(clippy::cast_precision_loss)]

use std::time::Instant;

use pgchangeling_micrograd::json::{self, Json};
use pgchangeling_micrograd::{Input, Neuron, PyRandom, Value, MLP};

const XS: [[f64; 3]; 4] = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, -1.0, -1.0]];
const YS: [f64; 4] = [1.0, -1.0, -1.0, 1.0];

fn floats(j: &Json) -> Vec<f64> {
    match j {
        Json::Arr(xs) => xs
            .iter()
            .map(|x| match x {
                Json::Float(f) => *f,
                Json::Int(d) => d.parse().unwrap(),
                _ => panic!("number"),
            })
            .collect(),
        _ => panic!("list"),
    }
}

/// Python's `sum()`: 0 + v0 + v1 + ..., with the int 0.
fn py_sum(items: &[Value]) -> Value {
    let mut acc = items[0].try_radd(0i64).unwrap();
    for v in &items[1..] {
        acc = &acc + v;
    }
    acc
}

fn demo_training(xs: &[Vec<f64>], ys: &[f64]) -> f64 {
    let mut rng = PyRandom::new(1337);
    let model = MLP::new(2, &[16, 16, 1], &mut rng);
    let params = model.parameters();
    let mut total = Value::new(0.0);
    for k in 0..10 {
        let inputs: Vec<Vec<Input>> =
            xs.iter().map(|r| r.iter().map(|v| Input::Val(Value::new(*v))).collect()).collect();
        let scores: Vec<Value> =
            inputs.iter().map(|x| model.call(x).unwrap().one().unwrap().clone()).collect();
        let losses: Vec<Value> = ys
            .iter()
            .zip(&scores)
            .map(|(yi, si)| si.try_rmul(-*yi).unwrap().try_radd(1i64).unwrap().relu())
            .collect();
        let data_loss = &py_sum(&losses) * (1.0 / losses.len() as f64);
        let squares: Vec<Value> = params.iter().map(|p| p * p).collect();
        let reg = &py_sum(&squares) * 1e-4;
        total = &data_loss + &reg;
        model.zero_grad();
        total.backward();
        let lr = 1.0 - 0.9 * f64::from(k) / 100.0;
        for p in &params {
            p.set_data(p.data() - lr * p.grad());
        }
    }
    total.data()
}

fn advanced_training() -> f64 {
    let mut rng = PyRandom::new(1337);
    let n = MLP::new(3, &[4, 4, 1], &mut rng);
    let params = n.parameters();
    let mut loss = Value::new(0.0);
    for _ in 0..50 {
        let terms: Vec<Value> = XS
            .iter()
            .zip(YS)
            .map(|(x, y)| {
                let x: Vec<Input> = x.iter().map(|v| Input::Num(*v)).collect();
                let out = n.call(&x).unwrap().one().unwrap().clone();
                (&out - y).pow(2)
            })
            .collect();
        loss = py_sum(&terms);
        n.zero_grad();
        loss.backward();
        for p in &params {
            p.set_data(p.data() + -0.05 * p.grad());
        }
    }
    loss.data()
}

fn neurons() -> f64 {
    let mut rng = PyRandom::new(1337);
    let mut total = 0.0;
    let x = [Input::Num(2.0), Input::Num(3.0), Input::Num(-1.0)];
    for _ in 0..10_000 {
        let n = Neuron::new(3, &mut rng);
        let y = n.call(&x).unwrap();
        y.backward();
        total += n.parameters().iter().fold(0.0, |acc, p| acc + p.grad());
    }
    total
}

type Run<'a> = (&'a str, Box<dyn Fn() -> f64 + 'a>);

fn main() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/bench/inputs.json"))
        .expect("bench/inputs.json");
    let data = json::parse(&text).ok().expect("JSON");
    let xs: Vec<Vec<f64>> = match data.get("xs").unwrap() {
        Json::Arr(rows) => rows.iter().map(floats).collect(),
        _ => panic!("rows"),
    };
    let ys = floats(data.get("ys").unwrap());
    let runs: [Run; 3] = [
        ("demo_training", Box::new(|| demo_training(&xs, &ys))),
        ("advanced_training", Box::new(advanced_training)),
        ("neurons", Box::new(neurons)),
    ];
    for (name, f) in &runs {
        let mut best = f64::INFINITY;
        let mut check = 0.0;
        for _ in 0..5 {
            let t = Instant::now();
            check = f();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{name}: {:.1} ms (checksum {})", best * 1000.0, pgchangeling_micrograd::pyfloat::repr(check));
    }
}
