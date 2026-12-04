#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
// Static analysis runs as `cargo clippy --all-targets -- -D warnings -W clippy::pedantic`.
// The pedantic lints allowed here, each for the reason given:
// Every fallible function returns this crate's `Error`, whose variants say when Python
// raises each one, so a per-function `# Errors` section would repeat it.
#![allow(clippy::missing_errors_doc)]
// The README is the crate's doc page; it names products and files in plain prose.
#![allow(clippy::doc_markdown)]
// The port must compare floats exactly where Python does (`x == 0`, `iw != iw.floor()`).
#![allow(clippy::float_cmp)]
// Casts between integer widths and to f64 follow Python's own conversions on purpose
// (int to float rounds; the Mersenne Twister works in 32-bit words), and the values cast
// are bounded where a cast could lose information (see each use).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap
)]

pub mod adapter;
pub mod bigint;
pub mod json;
pub mod nn;
pub mod number;
pub mod pyfloat;
pub mod pyrandom;
pub mod value;
pub mod viz;

pub use bigint::BigInt;
pub use nn::{Input, Layer, Neuron, Output, MLP};
pub use number::Number;
pub use pyrandom::PyRandom;
pub use value::{Exponent, Operand, Value, PYTHON_TOPO_DEPTH};
pub use viz::{draw_dot, trace};

use std::fmt;

/// Where the Python original raises an exception, the port returns one of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// `ZeroDivisionError`: zero raised to a negative power (so `x / 0` too).
    ZeroDivision,
    /// `OverflowError`: `math.exp` or `**` with a finite result too large for a float,
    /// or an integer exponent too large to convert to one.
    Overflow,
    /// A negative number raised to a fractional power, which Python answers with a
    /// complex number. The port has no complex numbers; the tapes call this
    /// `ComplexValue`.
    Complex,
    /// `RecursionError`: the graph is deeper than the depth limit given to
    /// [`Value::try_backward_limited`] or [`viz::trace_limited`].
    Recursion,
    /// `TypeError`: a layer of one neuron returns a single value, and a following layer
    /// with neurons tries to iterate over it.
    NotIterable,
}

impl Error {
    /// The Python exception type the original raises (or, for `Complex`, the name the
    /// tapes use).
    #[must_use]
    pub fn python_name(self) -> &'static str {
        match self {
            Error::ZeroDivision => "ZeroDivisionError",
            Error::Overflow => "OverflowError",
            Error::Complex => "ComplexValue",
            Error::Recursion => "RecursionError",
            Error::NotIterable => "TypeError",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Error::ZeroDivision => "zero raised to a negative power",
            Error::Overflow => "result too large for a float",
            Error::Complex => "a negative number raised to a fractional power is complex",
            Error::Recursion => "graph deeper than the depth limit",
            Error::NotIterable => "a single Value given where a list of inputs is needed",
        };
        write!(f, "{} ({})", text, self.python_name())
    }
}

impl std::error::Error for Error {}
