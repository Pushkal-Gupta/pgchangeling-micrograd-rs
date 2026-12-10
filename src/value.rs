//! `Value`: a scalar in a computation graph, with reverse-mode gradients.
//!
//! Each operation builds the same nodes the Python `Value` builds, in the same order, so
//! the rounding is the same: `a - b` is `a + (-b)`, `-b` is `b * -1`, `a / b` is
//! `a * b**-1`, and a plain number on either side becomes a constant node.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::number::Number;
use crate::pyfloat;
use crate::Error;

// Node ids start high so that, in DOT text, a node's name never looks like a small number
// that also appears in a label.
static NEXT_ID: AtomicU64 = AtomicU64::new(1_000_000_000_000);

/// The exponent of [`Value::try_pow`]: a Python `int` or `float`.
///
/// The two print differently in the node's op (`**2` and `**2.0`), and an integer
/// exponent minus one is computed exactly before it becomes a float, as Python does.
#[derive(Clone, Debug, PartialEq)]
pub enum Exponent {
    /// A Python `int` that fits in an `i64`.
    Int(i64),
    /// A Python `int` of any size, as decimal digits with an optional leading `-`.
    BigInt(String),
    /// A Python `float`.
    Float(f64),
}

impl From<i64> for Exponent {
    fn from(e: i64) -> Self {
        Exponent::Int(e)
    }
}

impl From<i32> for Exponent {
    fn from(e: i32) -> Self {
        Exponent::Int(e.into())
    }
}

impl From<f64> for Exponent {
    fn from(e: f64) -> Self {
        Exponent::Float(e)
    }
}

/// `float(n)` of a decimal integer: correctly rounded, `Overflow` when out of range.
fn int_text_to_f64(digits: &str) -> Result<f64, Error> {
    let x: f64 = digits.parse().map_err(|_| Error::Overflow)?;
    if x.is_infinite() {
        return Err(Error::Overflow);
    }
    Ok(x)
}

/// A decimal integer minus one, exactly.
fn int_text_minus_one(digits: &str) -> String {
    let (neg, mag) = match digits.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, digits),
    };
    let mut d: Vec<u8> = mag.bytes().map(|b| b - b'0').collect();
    if neg {
        // -(m) - 1 = -(m + 1)
        let mut i = d.len();
        loop {
            if i == 0 {
                d.insert(0, 1);
                break;
            }
            i -= 1;
            if d[i] == 9 {
                d[i] = 0;
            } else {
                d[i] += 1;
                break;
            }
        }
    } else if d.iter().all(|&x| x == 0) {
        return "-1".into();
    } else {
        let mut i = d.len();
        loop {
            i -= 1;
            if d[i] == 0 {
                d[i] = 9;
            } else {
                d[i] -= 1;
                break;
            }
        }
    }
    let s: String = d.iter().map(|x| char::from(b'0' + x)).collect();
    let s = s.trim_start_matches('0');
    let s = if s.is_empty() { "0" } else { s };
    if neg {
        format!("-{s}")
    } else {
        s.to_string()
    }
}

impl Exponent {
    /// An integer exponent from decimal digits: `Int` when it fits in an `i64`.
    #[must_use]
    pub fn from_int_text(digits: &str) -> Exponent {
        match digits.parse::<i64>() {
            Ok(v) => Exponent::Int(v),
            Err(_) => Exponent::BigInt(digits.to_string()),
        }
    }

    /// `str(e)` in Python: the text after `**` in the node's op.
    #[must_use]
    pub fn python_str(&self) -> String {
        match self {
            Exponent::Int(v) => v.to_string(),
            Exponent::BigInt(s) => s.clone(),
            Exponent::Float(f) => pyfloat::repr(*f),
        }
    }

    /// `float(e)`.
    pub(crate) fn to_f64(&self) -> Result<f64, Error> {
        match self {
            Exponent::Int(v) => Ok(*v as f64),
            Exponent::BigInt(s) => int_text_to_f64(s),
            Exponent::Float(f) => Ok(*f),
        }
    }

    /// `e - 1`, exact for an integer.
    fn minus_one(&self) -> Exponent {
        match self {
            Exponent::Int(v) => match v.checked_sub(1) {
                Some(w) => Exponent::Int(w),
                None => Exponent::BigInt(int_text_minus_one(&v.to_string())),
            },
            Exponent::BigInt(s) => Exponent::from_int_text(&int_text_minus_one(s)),
            Exponent::Float(f) => Exponent::Float(f - 1.0),
        }
    }

    /// `e` as a number.
    fn as_number(&self) -> Number {
        match self {
            Exponent::Int(v) => Number::from(*v),
            Exponent::BigInt(s) => {
                Number::Int(crate::bigint::BigInt::from_decimal(s).expect("integer text"))
            }
            Exponent::Float(f) => Number::Float(*f),
        }
    }
}

#[derive(Clone, Debug)]
enum Kind {
    Leaf,
    Add,
    Mul,
    /// Holds `t`, the forward result, which the gradient uses.
    Tanh(f64),
    Relu,
    Exp,
    Pow(Exponent),
}

struct Node {
    id: u64,
    data: Number,
    grad: f64,
    kind: Kind,
    /// The operands in order: two for `+` and `*` (the same node twice for `a + a`), one
    /// for the others, none for a leaf.
    args: Vec<Value>,
    label: String,
    /// Nodes on the longest path from here down to a leaf, this one included.
    height: usize,
}

impl Drop for Node {
    // Dropping a long chain one level at a time would use the call stack; this takes the
    // operands out first, so any depth drops in a loop.
    fn drop(&mut self) {
        let mut stack = std::mem::take(&mut self.args);
        while let Some(v) = stack.pop() {
            if let Ok(cell) = Rc::try_unwrap(v.0) {
                let mut node = cell.into_inner();
                stack.append(&mut node.args);
            }
        }
    }
}

/// A scalar node in a computation graph. Cloning a `Value` gives another handle to the
/// same node, as a Python name bound to the same object does.
#[derive(Clone)]
pub struct Value(Rc<RefCell<Node>>);

impl fmt::Debug for Value {
    /// `Value(data = <data>)`, as the Python `__repr__` writes it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Value(data = {})", self.0.borrow().data)
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// The other side of an operation: a node, or a plain number that becomes a constant
/// node, as `Value(otherVar)` does in Python.
#[derive(Clone, Debug)]
pub enum Operand {
    Val(Value),
    Num(Number),
}

impl From<&Value> for Operand {
    fn from(v: &Value) -> Self {
        Operand::Val(v.clone())
    }
}

impl From<Value> for Operand {
    fn from(v: Value) -> Self {
        Operand::Val(v)
    }
}

impl From<f64> for Operand {
    fn from(x: f64) -> Self {
        Operand::Num(Number::Float(x))
    }
}

impl From<i64> for Operand {
    fn from(x: i64) -> Self {
        Operand::Num(Number::from(x))
    }
}

impl From<Number> for Operand {
    fn from(n: Number) -> Self {
        Operand::Num(n)
    }
}

impl Operand {
    fn node(self) -> Value {
        match self {
            Operand::Val(v) => v,
            Operand::Num(n) => Value::from_number(n),
        }
    }
}

/// Python's default recursion limit less the frames above `backward()` when the tapes
/// were recorded: the deepest `build_topo` call that first visits its node is call 994,
/// and a call that finds its node already visited may be call 995 (see `fits_depth`).
pub const PYTHON_TOPO_DEPTH: usize = 994;

fn must<T>(r: Result<T, Error>, what: &str) -> T {
    r.unwrap_or_else(|err| panic!("{what}: {err}"))
}

impl Value {
    fn make(data: Number, kind: Kind, args: Vec<Value>) -> Value {
        let height = 1 + args.iter().map(|a| a.0.borrow().height).max().unwrap_or(0);
        Value(Rc::new(RefCell::new(Node {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            height,
            data,
            grad: 0.0,
            kind,
            args,
            label: String::new(),
        })))
    }

    /// `Value(data)` for a float: a leaf with gradient 0.
    #[must_use]
    pub fn new(data: f64) -> Value {
        Value::from_number(Number::Float(data))
    }

    /// `Value(data)` for a Python int or float.
    #[must_use]
    pub fn from_number(data: Number) -> Value {
        Value::make(data, Kind::Leaf, Vec::new())
    }

    /// `Value(data, label=label)`.
    #[must_use]
    pub fn with_label(data: f64, label: &str) -> Value {
        let v = Value::new(data);
        v.set_label(label);
        v
    }

    /// `v.data` as a float (an int too large for one gives an infinity; see
    /// [`Value::number`] for the exact value).
    #[must_use]
    pub fn data(&self) -> f64 {
        self.0.borrow().data.to_f64_lossy()
    }

    /// `v.data`, exactly: a float, or an int when the graph made one.
    #[must_use]
    pub fn number(&self) -> Number {
        self.0.borrow().data.clone()
    }

    /// `repr(v)`: `Value(data = <data>)`. Python refuses to write an int of more than
    /// 4,300 digits (`ValueError`); this returns `None` there.
    #[must_use]
    pub fn python_repr(&self) -> Option<String> {
        let n = self.number();
        if let Number::Int(i) = &n {
            let digits = i.to_decimal();
            if digits.trim_start_matches('-').len() > 4300 {
                return None;
            }
        }
        Some(format!("Value(data = {n})"))
    }

    /// `v.data = x`.
    pub fn set_data(&self, x: f64) {
        self.0.borrow_mut().data = Number::Float(x);
    }

    /// `v.grad`.
    #[must_use]
    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    /// `v.grad = g`.
    pub fn set_grad(&self, g: f64) {
        self.0.borrow_mut().grad = g;
    }

    /// `v.label`.
    #[must_use]
    pub fn label(&self) -> String {
        self.0.borrow().label.clone()
    }

    /// `v.label = text`.
    pub fn set_label(&self, text: &str) {
        self.0.borrow_mut().label = text.to_string();
    }

    /// `v._op`: `""` for a leaf, then `+`, `*`, `tanh`, `ReLU`, `exp` or `**<exponent>`.
    #[must_use]
    pub fn op(&self) -> String {
        match &self.0.borrow().kind {
            Kind::Leaf => String::new(),
            Kind::Add => "+".into(),
            Kind::Mul => "*".into(),
            Kind::Tanh(_) => "tanh".into(),
            Kind::Relu => "ReLU".into(),
            Kind::Exp => "exp".into(),
            Kind::Pow(e) => format!("**{}", e.python_str()),
        }
    }

    /// `v._prev`: the distinct operands (one for `a + a`), in operand order. Python keeps
    /// them in a set, whose order follows memory addresses.
    #[must_use]
    pub fn children(&self) -> Vec<Value> {
        let node = self.0.borrow();
        let mut out: Vec<Value> = Vec::with_capacity(node.args.len());
        for a in &node.args {
            if !out.iter().any(|o| o.same(a)) {
                out.push(a.clone());
            }
        }
        out
    }

    /// True when both handles point at the same node (Python's `is`).
    #[must_use]
    pub fn same(&self, other: &Value) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// A number that identifies the node while it lives.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.0.borrow().id
    }

    fn add_grad(&self, g: f64) {
        self.0.borrow_mut().grad += g;
    }

    /// `self + other`.
    pub fn try_add(&self, other: impl Into<Operand>) -> Result<Value, Error> {
        let other = other.into().node();
        let data = self.number().add(&other.number())?;
        Ok(Value::make(data, Kind::Add, vec![self.clone(), other]))
    }

    /// `other + self` for a number: Python's `__radd__`, which is `self + other`.
    pub fn try_radd(&self, other: impl Into<Number>) -> Result<Value, Error> {
        self.try_add(Operand::Num(other.into()))
    }

    /// `self * other`.
    pub fn try_mul(&self, other: impl Into<Operand>) -> Result<Value, Error> {
        let other = other.into().node();
        let data = self.number().mul(&other.number())?;
        Ok(Value::make(data, Kind::Mul, vec![self.clone(), other]))
    }

    /// `other * self` for a number: Python's `__rmul__`, which is `self * other`.
    pub fn try_rmul(&self, other: impl Into<Number>) -> Result<Value, Error> {
        self.try_mul(Operand::Num(other.into()))
    }

    /// `-self`: `self * -1`, with `-1` the int.
    pub fn try_neg(&self) -> Result<Value, Error> {
        self.try_mul(Operand::Num(Number::from(-1i64)))
    }

    /// `self - other`: `self + (-other)`.
    pub fn try_sub(&self, other: impl Into<Operand>) -> Result<Value, Error> {
        match other.into() {
            Operand::Val(v) => self.try_add(v.try_neg()?),
            Operand::Num(n) => self.try_add(Operand::Num(n.neg())),
        }
    }

    /// `other - self` for a number: Python's `__rsub__`, `other + (-self)`, which is
    /// `(-self) + other`.
    pub fn try_rsub(&self, other: impl Into<Number>) -> Result<Value, Error> {
        self.try_neg()?.try_add(Operand::Num(other.into()))
    }

    /// `self / other`: `self * other**-1`, the power taken on the node, or on the plain
    /// number when `other` is one.
    pub fn try_div(&self, other: impl Into<Operand>) -> Result<Value, Error> {
        match other.into() {
            Operand::Val(v) => self.try_mul(v.try_pow(-1)?),
            Operand::Num(n) => self.try_mul(Operand::Num(n.pow(&Exponent::Int(-1))?)),
        }
    }

    /// `other / self` for a number: Python's `__rtruediv__`, `self**-1 * other`.
    pub fn try_rdiv(&self, other: impl Into<Number>) -> Result<Value, Error> {
        self.try_pow(-1)?.try_mul(Operand::Num(other.into()))
    }

    /// `self ** e`.
    pub fn try_pow(&self, e: impl Into<Exponent>) -> Result<Value, Error> {
        let e = e.into();
        let data = self.number().pow(&e)?;
        Ok(Value::make(data, Kind::Pow(e), vec![self.clone()]))
    }

    /// `self ** e`; panics where Python raises (see [`Value::try_pow`]).
    #[must_use]
    pub fn pow(&self, e: impl Into<Exponent>) -> Value {
        must(self.try_pow(e), "pow")
    }

    /// `self.tanh()`, computed as `(exp(2x) - 1) / (exp(2x) + 1)` as the original does,
    /// so `x > 354.9` raises `Overflow` (from `math.exp`) and an infinite `x` gives NaN.
    pub fn try_tanh(&self) -> Result<Value, Error> {
        let two_x = Number::from(2i64).mul(&self.number())?;
        let e = pyfloat::exp(two_x.to_f64()?)?;
        let t = (e - 1.0) / (e + 1.0);
        Ok(Value::make(Number::Float(t), Kind::Tanh(t), vec![self.clone()]))
    }

    /// `self.tanh()`; panics where Python raises.
    #[must_use]
    pub fn tanh(&self) -> Value {
        must(self.try_tanh(), "tanh")
    }

    /// `self.relu()`: the int `0` when `data < 0`, else `data` itself (so NaN and -0.0
    /// pass through).
    #[must_use]
    pub fn relu(&self) -> Value {
        let x = self.number();
        let data = if x.lt_zero() { Number::from(0i64) } else { x };
        Value::make(data, Kind::Relu, vec![self.clone()])
    }

    /// `self.exp()`.
    pub fn try_exp(&self) -> Result<Value, Error> {
        let data = pyfloat::exp(self.number().to_f64()?)?;
        Ok(Value::make(Number::Float(data), Kind::Exp, vec![self.clone()]))
    }

    /// `self.exp()`; panics where Python raises.
    #[must_use]
    pub fn exp(&self) -> Value {
        must(self.try_exp(), "exp")
    }

    /// `backward()`: set this node's gradient to 1 and push gradients to every node it
    /// depends on, adding to what they hold (call `zero_grad` between steps).
    ///
    /// The graph is walked without recursion, so any depth works. Python's walk recurses
    /// and raises `RecursionError` on deep graphs; [`Value::try_backward_limited`] gives
    /// that behaviour.
    pub fn try_backward(&self) -> Result<(), Error> {
        self.try_backward_limited(None)
    }

    /// `backward()`; panics where Python raises.
    pub fn backward(&self) {
        must(self.try_backward(), "backward");
    }

    /// `backward()`, failing with `Recursion` (before any gradient but this node's own is
    /// touched) when the depth-first walk would nest deeper than `depth_limit` calls, as
    /// Python's recursive `build_topo` does at its recursion limit.
    pub fn try_backward_limited(&self, depth_limit: Option<usize>) -> Result<(), Error> {
        self.set_grad(1.0);
        let topo = topo_order(self, depth_limit)?;
        for node in topo.iter().rev() {
            node.run_backward()?;
        }
        Ok(())
    }

    fn run_backward(&self) -> Result<(), Error> {
        let (kind, args, grad) = {
            let n = self.0.borrow();
            (n.kind.clone(), n.args.clone(), n.grad)
        };
        match kind {
            Kind::Leaf => {}
            Kind::Add => {
                args[0].add_grad(1.0 * grad);
                args[1].add_grad(1.0 * grad);
            }
            Kind::Mul => {
                let (a, b) = (&args[0], &args[1]);
                a.add_grad(b.number().to_f64()? * grad);
                b.add_grad(a.number().to_f64()? * grad);
            }
            Kind::Tanh(t) => {
                let t2 = pyfloat::pow(t, 2.0)?;
                args[0].add_grad((1.0 - t2) * grad);
            }
            Kind::Relu => {
                let gate = if self.number().gt_zero() { 1.0 } else { 0.0 };
                args[0].add_grad(gate * grad);
            }
            Kind::Exp => {
                args[0].add_grad(self.number().to_f64()? * grad);
            }
            Kind::Pow(e) => {
                // otherVar * (self.data ** (otherVar - 1)) * output.grad
                let a = &args[0];
                let p = a.number().pow(&e.minus_one())?;
                let d = e.as_number().mul(&p)?;
                a.add_grad(d.to_f64()? * grad);
            }
        }
        Ok(())
    }
}

/// The nodes `root` depends on, children before parents: Python's `build_topo`, walked
/// with an explicit stack in operand order. With a depth limit it first decides, by
/// [`fits_depth`], whether Python's recursive walk would stay within it.
pub(crate) fn topo_order(root: &Value, depth_limit: Option<usize>) -> Result<Vec<Value>, Error> {
    let mut topo = Vec::new();
    let mut visited: HashSet<u64> = HashSet::new();
    visited.insert(root.id());
    let mut stack: Vec<(Value, Vec<Value>, usize)> = vec![(root.clone(), root.children(), 0)];
    while let Some(top) = stack.last_mut() {
        if top.2 < top.1.len() {
            let child = top.1[top.2].clone();
            top.2 += 1;
            if visited.insert(child.id()) {
                let kids = child.children();
                stack.push((child, kids, 0));
            }
        } else {
            let (v, _, _) = stack.pop().expect("non-empty");
            topo.push(v);
        }
    }
    if let Some(limit) = depth_limit {
        // No call is deeper than the longest path from the root, so most graphs stop here.
        if root.0.borrow().height > limit && !fits_depth(&topo, limit) {
            return Err(Error::Recursion);
        }
    }
    Ok(topo)
}

/// Child orders tried by [`fits_depth`] when the answer depends on the order.
const DEPTH_TRIALS: u64 = 63;

/// In those trials, the chance that a node's first operand is walked first. Measured, not
/// derived: CPython 3.11 puts a node's two children in a set whose order follows their
/// addresses, and on graphs recorded under ten memory layouts the walk that keeps operand
/// order with this chance agreed best with the original (see LOG.md, section 10).
const OPERAND_ORDER_CHANCE: f64 = 0.7;

/// Whether Python's recursive walk (`build_topo`, or `trace`'s `build`) of `topo`, whose
/// last node is the root, stays within `limit` nested calls. Called only when the root's
/// longest path is longer than `limit`.
///
/// On CPython 3.11 a call that finds its node unvisited also calls `set.add`, a C call
/// that takes one more level of the same budget, so a first visit fails beyond `limit`
/// and a revisit only beyond `limit + 1` (the root is call 1). The depth at which a node
/// is first reached depends on the order of each node's two children, which follows
/// memory addresses. If some node lies deeper than `limit` on its shortest path, every
/// order fails. Otherwise the answer is the one most of `DEPTH_TRIALS` seeded walks give,
/// each node's operands taken in order with chance `OPERAND_ORDER_CHANCE`: Python's
/// likelier answer. The original's own answer to such a graph can change with the layout.
fn fits_depth(topo: &[Value], limit: usize) -> bool {
    let n = topo.len();
    let index: std::collections::HashMap<u64, usize> =
        topo.iter().enumerate().map(|(i, v)| (v.id(), i)).collect();
    let kids: Vec<Vec<usize>> =
        topo.iter().map(|v| v.children().iter().map(|c| index[&c.id()]).collect()).collect();
    let root = n - 1;
    // Shortest call depth of each node; parents come after children in topo.
    let mut shortest = vec![usize::MAX; n];
    shortest[root] = 1;
    for i in (0..n).rev() {
        for &c in &kids[i] {
            shortest[c] = shortest[c].min(shortest[i].saturating_add(1));
        }
    }
    if shortest.iter().any(|&d| d > limit) {
        return false;
    }
    let mut seed: u64 = 0;
    let fits = (0..DEPTH_TRIALS).filter(|_| walk_fits(&kids, root, limit, &mut seed)).count();
    fits as u64 * 2 > DEPTH_TRIALS
}

/// splitmix64: the next pseudo-random number from `state`, as a float in [0, 1).
fn next_random(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as f64 / 18_446_744_073_709_551_616.0
}

/// One depth-first walk from `root`, each node's two children in operand order with
/// chance `OPERAND_ORDER_CHANCE`: false when a first visit lies deeper than `limit` or a
/// revisit deeper than `limit + 1`.
fn walk_fits(kids: &[Vec<usize>], root: usize, limit: usize, seed: &mut u64) -> bool {
    let order = |i: usize, seed: &mut u64| {
        let mut k = kids[i].clone();
        if k.len() == 2 && next_random(seed) >= OPERAND_ORDER_CHANCE {
            k.swap(0, 1);
        }
        k
    };
    let mut visited = vec![false; kids.len()];
    visited[root] = true;
    let mut stack: Vec<(Vec<usize>, usize)> = vec![(order(root, seed), 0)];
    while let Some(top) = stack.last_mut() {
        if top.1 < top.0.len() {
            let c = top.0[top.1];
            top.1 += 1;
            let depth = stack.len() + 1;
            if visited[c] {
                if depth > limit + 1 {
                    return false;
                }
            } else {
                if depth > limit {
                    return false;
                }
                visited[c] = true;
                let k = order(c, seed);
                stack.push((k, 0));
            }
        } else {
            stack.pop();
        }
    }
    true
}

// --- operators: each panics where Python raises; the try_ methods return the error ----

macro_rules! ops {
    ($($tr:ident $m:ident $try:ident $rtry:ident),*) => {$(
        impl $tr<&Value> for &Value {
            type Output = Value;
            fn $m(self, rhs: &Value) -> Value { must(self.$try(rhs), stringify!($m)) }
        }
        impl $tr<f64> for &Value {
            type Output = Value;
            fn $m(self, rhs: f64) -> Value { must(self.$try(rhs), stringify!($m)) }
        }
        impl $tr<&Value> for f64 {
            type Output = Value;
            fn $m(self, rhs: &Value) -> Value { must(rhs.$rtry(self), stringify!($m)) }
        }
        impl $tr<Value> for Value {
            type Output = Value;
            fn $m(self, rhs: Value) -> Value { (&self).$m(&rhs) }
        }
        impl $tr<&Value> for Value {
            type Output = Value;
            fn $m(self, rhs: &Value) -> Value { (&self).$m(rhs) }
        }
        impl $tr<Value> for &Value {
            type Output = Value;
            fn $m(self, rhs: Value) -> Value { self.$m(&rhs) }
        }
        impl $tr<f64> for Value {
            type Output = Value;
            fn $m(self, rhs: f64) -> Value { (&self).$m(rhs) }
        }
        impl $tr<Value> for f64 {
            type Output = Value;
            fn $m(self, rhs: Value) -> Value { self.$m(&rhs) }
        }
    )*};
}

ops!(Add add try_add try_radd, Sub sub try_sub try_rsub, Mul mul try_mul try_rmul,
     Div div try_div try_rdiv);

impl Neg for &Value {
    type Output = Value;
    /// `-v`: `v * -1`.
    fn neg(self) -> Value {
        must(self.try_neg(), "neg")
    }
}

impl Neg for Value {
    type Output = Value;
    fn neg(self) -> Value {
        -&self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minus_one_is_exact() {
        assert_eq!(int_text_minus_one("1000"), "999");
        assert_eq!(int_text_minus_one("0"), "-1");
        assert_eq!(int_text_minus_one("1"), "0");
        assert_eq!(int_text_minus_one("-999"), "-1000");
        assert_eq!(int_text_minus_one("100000000000000000000001"), "100000000000000000000000");
    }

    #[test]
    fn notebook_neuron() {
        // micrograd_basics.ipynb: o = tanh(x1*w1 + x2*w2 + b), every grad by hand.
        let x1 = Value::new(2.0);
        let x2 = Value::new(0.0);
        let w1 = Value::new(-3.0);
        let w2 = Value::new(1.0);
        let b = Value::new(6.881_373_587_019_543);
        let n = &(&(&x1 * &w1) + &(&x2 * &w2)) + &b;
        let o = n.tanh();
        o.backward();
        assert!((o.data() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        assert!((n.grad() - 0.5).abs() < 1e-12);
        assert!((x1.grad() + 1.5).abs() < 1e-12);
        assert!((w1.grad() - 1.0).abs() < 1e-12);
        assert!((x2.grad() - 0.5).abs() < 1e-12);
        assert_eq!(w2.grad(), 0.0);
    }

    #[test]
    fn reused_node_gets_both_contributions() {
        let a = Value::new(3.0);
        let b = &a + &a;
        assert_eq!(b.children().len(), 1);
        b.backward();
        assert_eq!(a.grad(), 2.0);
    }

    #[test]
    fn deep_chain_needs_no_stack() {
        let mut v = Value::new(0.5);
        for _ in 0..200_000 {
            v = &v + 1.0;
        }
        v.backward();
        assert_eq!(
            v.try_backward_limited(Some(PYTHON_TOPO_DEPTH)),
            Err(Error::Recursion)
        );
    }
}
