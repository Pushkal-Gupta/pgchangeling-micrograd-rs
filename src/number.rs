//! A node's data: a Python `float` or a Python `int`, with Python's mixed arithmetic.
//!
//! Two ints give an exact int; an int meeting a float is converted to a float first,
//! which raises `OverflowError` when the int is too large for one.

use std::fmt;

use crate::bigint::BigInt;
use crate::pyfloat;
use crate::value::Exponent;
use crate::Error;

#[derive(Clone, Debug, PartialEq)]
pub enum Number {
    Int(BigInt),
    Float(f64),
}

impl From<f64> for Number {
    fn from(x: f64) -> Self {
        Number::Float(x)
    }
}

impl From<i64> for Number {
    fn from(v: i64) -> Self {
        Number::Int(BigInt::from_i64(v))
    }
}

impl fmt::Display for Number {
    /// `str()` of the number: digits for an int, `repr()` for a float.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Number::Int(i) => f.write_str(&i.to_decimal()),
            Number::Float(x) => f.write_str(&pyfloat::repr(*x)),
        }
    }
}

impl Number {
    /// `float(n)`: `Overflow` for an int too large for a float.
    pub fn to_f64(&self) -> Result<f64, Error> {
        match self {
            Number::Float(x) => Ok(*x),
            Number::Int(i) => i.to_f64().ok_or(Error::Overflow),
        }
    }

    /// As a float, with an int too large for one given as an infinity of its sign.
    #[must_use]
    pub fn to_f64_lossy(&self) -> f64 {
        match self {
            Number::Float(x) => *x,
            Number::Int(i) => i.to_f64().unwrap_or(if i.is_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }),
        }
    }

    /// `-n`.
    #[must_use]
    pub fn neg(&self) -> Number {
        match self {
            Number::Int(i) => Number::Int(i.neg()),
            Number::Float(x) => Number::Float(-x),
        }
    }

    /// `n < 0`.
    #[must_use]
    pub fn lt_zero(&self) -> bool {
        match self {
            Number::Int(i) => i.is_negative(),
            Number::Float(x) => *x < 0.0,
        }
    }

    /// `n > 0`.
    #[must_use]
    pub fn gt_zero(&self) -> bool {
        match self {
            Number::Int(i) => i.is_positive(),
            Number::Float(x) => *x > 0.0,
        }
    }

    /// `a + b`.
    pub fn add(&self, o: &Number) -> Result<Number, Error> {
        match (self, o) {
            (Number::Int(a), Number::Int(b)) => Ok(Number::Int(a.add(b))),
            _ => Ok(Number::Float(self.to_f64()? + o.to_f64()?)),
        }
    }

    /// `a * b`.
    pub fn mul(&self, o: &Number) -> Result<Number, Error> {
        match (self, o) {
            (Number::Int(a), Number::Int(b)) => Ok(Number::Int(a.mul(b))),
            _ => Ok(Number::Float(self.to_f64()? * o.to_f64()?)),
        }
    }

    /// `a ** e`: exact for an int to a non-negative int, else `CPython`'s float power with
    /// both sides converted to floats.
    pub fn pow(&self, e: &Exponent) -> Result<Number, Error> {
        if let Number::Int(a) = self {
            match e {
                Exponent::Int(v) if *v >= 0 => return Ok(Number::Int(a.pow(*v as u64))),
                Exponent::BigInt(t) if !t.starts_with('-') => {
                    // A huge exponent: only 0, 1 and -1 give an answer Python can finish.
                    if !a.is_unit_or_zero() {
                        return Err(Error::Overflow);
                    }
                    let odd = t.bytes().last().is_some_and(|d| (d - b'0') % 2 == 1);
                    return Ok(Number::Int(a.pow(if odd { 1 } else { 2 })));
                }
                _ => {}
            }
        }
        Ok(Number::Float(pyfloat::pow(self.to_f64()?, e.to_f64()?)?))
    }

    /// `"%.4f" % n`.
    pub fn fixed4(&self) -> Result<String, Error> {
        Ok(pyfloat::fixed4(self.to_f64()?))
    }
}
