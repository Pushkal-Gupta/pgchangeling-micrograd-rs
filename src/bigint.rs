//! Integers of any size, for the Python `int` data a graph can hold: `relu` of a negative
//! number gives the int `0`, `-v` multiplies by the int `-1`, and from there `+`, `*` and
//! `**` with a non-negative integer exponent stay exact, as Python's `int` does.

use std::cmp::Ordering;
use std::fmt::Write as _;

/// A signed integer of any size: sign and magnitude, base 2**32, least significant first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigInt {
    neg: bool,
    mag: Vec<u32>,
}

fn trim(mut v: Vec<u32>) -> Vec<u32> {
    while v.last() == Some(&0) {
        v.pop();
    }
    v
}

fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);
    let mut carry = 0u64;
    for i in 0..a.len().max(b.len()) {
        let s = u64::from(*a.get(i).unwrap_or(&0)) + u64::from(*b.get(i).unwrap_or(&0)) + carry;
        out.push(s as u32);
        carry = s >> 32;
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    out
}

/// `a - b` for `a >= b`.
fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for (i, &x) in a.iter().enumerate() {
        let mut d = i64::from(x) - i64::from(*b.get(i).unwrap_or(&0)) - borrow;
        borrow = 0;
        if d < 0 {
            d += 1 << 32;
            borrow = 1;
        }
        out.push(d as u32);
    }
    trim(out)
}

fn mul_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &y) in b.iter().enumerate() {
            let t = u64::from(x) * u64::from(y) + u64::from(out[i + j]) + carry;
            out[i + j] = t as u32;
            carry = t >> 32;
        }
        let mut k = i + b.len();
        while carry > 0 {
            let t = u64::from(out[k]) + carry;
            out[k] = t as u32;
            carry = t >> 32;
            k += 1;
        }
    }
    trim(out)
}

impl BigInt {
    #[must_use]
    pub fn zero() -> BigInt {
        BigInt { neg: false, mag: Vec::new() }
    }

    #[must_use]
    pub fn from_i64(v: i64) -> BigInt {
        let m = v.unsigned_abs();
        let mag = trim(vec![m as u32, (m >> 32) as u32]);
        BigInt { neg: v < 0 && !mag.is_empty(), mag }
    }

    /// From decimal digits with an optional leading `-`.
    #[must_use]
    pub fn from_decimal(text: &str) -> Option<BigInt> {
        let (neg, digits) = match text.strip_prefix('-') {
            Some(d) => (true, d),
            None => (false, text),
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut mag: Vec<u32> = Vec::new();
        for chunk in digits.as_bytes().chunks(9) {
            let mut scale = 1u64;
            let mut val = 0u64;
            for &b in chunk {
                scale *= 10;
                val = val * 10 + u64::from(b - b'0');
            }
            let mut carry = val;
            for limb in &mut mag {
                let t = u64::from(*limb) * scale + carry;
                *limb = t as u32;
                carry = t >> 32;
            }
            while carry > 0 {
                mag.push(carry as u32);
                carry >>= 32;
            }
        }
        let mag = trim(mag);
        Some(BigInt { neg: neg && !mag.is_empty(), mag })
    }

    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.mag.is_empty()
    }

    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.neg
    }

    #[must_use]
    pub fn is_positive(&self) -> bool {
        !self.neg && !self.mag.is_empty()
    }

    #[must_use]
    pub fn neg(&self) -> BigInt {
        BigInt { neg: !self.neg && !self.mag.is_empty(), mag: self.mag.clone() }
    }

    #[must_use]
    pub fn add(&self, o: &BigInt) -> BigInt {
        if self.neg == o.neg {
            return BigInt { neg: self.neg, mag: add_mag(&self.mag, &o.mag) };
        }
        match cmp_mag(&self.mag, &o.mag) {
            Ordering::Equal => BigInt::zero(),
            Ordering::Greater => BigInt { neg: self.neg, mag: sub_mag(&self.mag, &o.mag) },
            Ordering::Less => BigInt { neg: o.neg, mag: sub_mag(&o.mag, &self.mag) },
        }
    }

    #[must_use]
    pub fn mul(&self, o: &BigInt) -> BigInt {
        let mag = mul_mag(&self.mag, &o.mag);
        BigInt { neg: (self.neg != o.neg) && !mag.is_empty(), mag }
    }

    /// `self ** e` for `e >= 0`, by repeated squaring.
    #[must_use]
    pub fn pow(&self, mut e: u64) -> BigInt {
        let mut base = self.clone();
        let mut acc = BigInt::from_i64(1);
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(&base);
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }

    /// The magnitude is 0 or 1, so every power is cheap.
    #[must_use]
    pub fn is_unit_or_zero(&self) -> bool {
        self.mag.is_empty() || (self.mag.len() == 1 && self.mag[0] == 1)
    }

    /// Decimal digits with a leading `-` when negative, as `str()` writes an int.
    #[must_use]
    pub fn to_decimal(&self) -> String {
        if self.mag.is_empty() {
            return "0".into();
        }
        let mut parts: Vec<u32> = Vec::new();
        let mut cur = self.mag.clone();
        while !cur.is_empty() {
            let mut rem = 0u64;
            for limb in cur.iter_mut().rev() {
                let t = (rem << 32) | u64::from(*limb);
                *limb = (t / 1_000_000_000) as u32;
                rem = t % 1_000_000_000;
            }
            parts.push(rem as u32);
            cur = trim(cur);
        }
        let mut s = String::new();
        if self.neg {
            s.push('-');
        }
        let mut rest = parts.iter().rev();
        if let Some(first) = rest.next() {
            s.push_str(&first.to_string());
        }
        for p in rest {
            let _ = write!(s, "{p:09}");
        }
        s
    }

    /// `float(n)`: correctly rounded (half to even); `None` when Python raises
    /// `OverflowError` (the rounded value is 2**1024 or more).
    #[must_use]
    pub fn to_f64(&self) -> Option<f64> {
        let x: f64 = self.to_decimal().parse().ok()?;
        x.is_finite().then_some(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_round_trip_and_arithmetic() {
        let a = BigInt::from_decimal("123456789012345678901234567890").unwrap();
        assert_eq!(a.to_decimal(), "123456789012345678901234567890");
        let b = BigInt::from_i64(-987_654_321);
        assert_eq!(a.add(&b).to_decimal(), "123456789012345678900246913569");
        assert_eq!(b.add(&a.neg()).to_decimal(), "-123456789012345678902222222211");
        assert_eq!(a.mul(&b).to_decimal(), "-121932631124828532112482853211126352690");
        assert_eq!(BigInt::from_i64(2).pow(100).to_decimal(), "1267650600228229401496703205376");
        assert_eq!(BigInt::from_i64(0).pow(0).to_decimal(), "1");
        assert_eq!(BigInt::from_i64(-1).neg().add(&BigInt::from_i64(-1)).to_decimal(), "0");
        assert!(BigInt::from_i64(2).pow(1024).to_f64().is_none());
        assert_eq!(BigInt::from_i64(2).pow(1023).to_f64(), Some(2f64.powi(1023)));
        assert!(BigInt::from_i64(-1).is_unit_or_zero());
        assert!(!BigInt::from_i64(2).is_unit_or_zero());
    }
}
