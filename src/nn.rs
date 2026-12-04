//! `Neuron`, `Layer` and `MLP`, built on [`Value`], with weights drawn from
//! [`PyRandom`] exactly as Python's `random.uniform(-1, 1)` draws them.

use crate::pyrandom::PyRandom;
use crate::value::Value;
use crate::Error;

/// One input to a neuron: a plain number (it becomes a constant node when multiplied) or
/// a node, whose gradient `backward()` then fills in.
#[derive(Clone, Debug)]
pub enum Input {
    Num(f64),
    Val(Value),
}

impl From<f64> for Input {
    fn from(x: f64) -> Self {
        Input::Num(x)
    }
}

impl From<Value> for Input {
    fn from(v: Value) -> Self {
        Input::Val(v)
    }
}

impl From<&Value> for Input {
    fn from(v: &Value) -> Self {
        Input::Val(v.clone())
    }
}

/// What a layer returns, and so what the next layer is given: Python's `Layer.__call__`
/// returns the single `Value` when it has one neuron and a list otherwise.
#[derive(Clone, Debug)]
pub enum Output {
    One(Value),
    Many(Vec<Input>),
}

impl Output {
    /// The single value, when there is one.
    #[must_use]
    pub fn one(&self) -> Option<&Value> {
        match self {
            Output::One(v) => Some(v),
            Output::Many(_) => None,
        }
    }

    /// The list, when there is one.
    #[must_use]
    pub fn many(&self) -> Option<&[Input]> {
        match self {
            Output::One(_) => None,
            Output::Many(xs) => Some(xs),
        }
    }
}

/// `Neuron(nin)`: `nin` weights and a bias, each `uniform(-1, 1)`.
#[derive(Clone, Debug)]
pub struct Neuron {
    pub w: Vec<Value>,
    pub b: Value,
}

fn count(n: i64) -> usize {
    usize::try_from(n).unwrap_or(0) // range(n) of a negative n is empty
}

impl Neuron {
    /// Weights first, then the bias, in the order Python draws them.
    pub fn new(nin: i64, rng: &mut PyRandom) -> Neuron {
        let w = (0..count(nin)).map(|_| Value::new(rng.uniform(-1.0, 1.0))).collect();
        let b = Value::new(rng.uniform(-1.0, 1.0));
        Neuron { w, b }
    }

    /// `tanh(b + w[0]*x[0] + w[1]*x[1] + ...)`, pairing weights and inputs as `zip` does:
    /// the shorter of the two sets the count.
    pub fn call(&self, x: &[Input]) -> Result<Value, Error> {
        let mut act = self.b.clone();
        for (wi, xi) in self.w.iter().zip(x) {
            let term = match xi {
                Input::Num(n) => wi * *n,
                Input::Val(v) => wi * v,
            };
            act = &act + &term;
        }
        act.try_tanh()
    }

    /// `w + [b]`.
    #[must_use]
    pub fn parameters(&self) -> Vec<Value> {
        let mut p = self.w.clone();
        p.push(self.b.clone());
        p
    }
}

/// `Layer(nin, nout)`: `nout` neurons of `nin` inputs.
#[derive(Clone, Debug)]
pub struct Layer {
    pub neurons: Vec<Neuron>,
}

impl Layer {
    pub fn new(nin: i64, nout: i64, rng: &mut PyRandom) -> Layer {
        Layer { neurons: (0..count(nout)).map(|_| Neuron::new(nin, rng)).collect() }
    }

    /// Each neuron on `x`. Given a single value (from a layer of one neuron), a layer with
    /// any neurons fails with `NotIterable`, as Python's `zip` does on a `Value`.
    pub fn call(&self, x: &Output) -> Result<Output, Error> {
        let inputs = match x {
            Output::Many(xs) => xs.as_slice(),
            Output::One(_) if self.neurons.is_empty() => &[],
            Output::One(_) => return Err(Error::NotIterable),
        };
        let mut outs = Vec::with_capacity(self.neurons.len());
        for n in &self.neurons {
            outs.push(n.call(inputs)?);
        }
        Ok(match (outs.pop(), outs.is_empty()) {
            (Some(only), true) => Output::One(only),
            (last, _) => {
                outs.extend(last);
                Output::Many(outs.into_iter().map(Input::Val).collect())
            }
        })
    }

    pub fn parameters(&self) -> Vec<Value> {
        self.neurons.iter().flat_map(Neuron::parameters).collect()
    }
}

/// `MLP(nin, nouts)`: one layer per entry of `nouts`.
#[derive(Clone, Debug)]
pub struct MLP {
    pub layers: Vec<Layer>,
}

impl MLP {
    pub fn new(nin: i64, nouts: &[i64], rng: &mut PyRandom) -> MLP {
        let mut sz = vec![nin];
        sz.extend_from_slice(nouts);
        MLP { layers: (0..nouts.len()).map(|i| Layer::new(sz[i], sz[i + 1], rng)).collect() }
    }

    /// The layers in turn. With no layers the input comes back as it was given.
    pub fn call(&self, x: &[Input]) -> Result<Output, Error> {
        let mut cur = Output::Many(x.to_vec());
        for layer in &self.layers {
            cur = layer.call(&cur)?;
        }
        Ok(cur)
    }

    pub fn parameters(&self) -> Vec<Value> {
        self.layers.iter().flat_map(Layer::parameters).collect()
    }

    /// Set every parameter's gradient to 0.
    pub fn zero_grad(&self) {
        for p in self.parameters() {
            p.set_grad(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_layer_of_one_breaks_the_next() {
        let mut rng = PyRandom::new(1);
        let m = MLP::new(2, &[1, 3], &mut rng);
        let x = [Input::Num(1.0), Input::Num(2.0)];
        assert!(matches!(m.call(&x), Err(Error::NotIterable)));
        let m = MLP::new(2, &[1, 0], &mut rng);
        assert!(matches!(m.call(&x), Ok(Output::Many(v)) if v.is_empty()));
    }

    #[test]
    fn parameter_count() {
        let mut rng = PyRandom::new(1337);
        let m = MLP::new(2, &[16, 16, 1], &mut rng);
        assert_eq!(m.parameters().len(), 337);
    }
}
