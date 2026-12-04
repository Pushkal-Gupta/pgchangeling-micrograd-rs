//! Python's float rules where they differ from Rust's: `x ** y` (`CPython`'s `float_pow`),
//! `math.exp`, `repr(x)` and `"%.4f" % x`.
//!
//! Both sides call the same C library for `pow` and `exp`; what differs is the special
//! cases around them, which Python decides itself before and after the call.

use crate::Error;

/// `fmod(fabs(x), 2.0) == 1.0`: `CPython`'s `DOUBLE_IS_ODD_INTEGER`.
fn is_odd_integer(x: f64) -> bool {
    (x.abs() % 2.0) == 1.0
}

/// `iv ** iw` for two floats, as `CPython`'s `float_pow` computes it.
///
/// Errors as Python raises them: `ZeroDivision` for zero to a negative power, `Overflow`
/// when a finite result is out of range, and `Complex` for a negative number to a
/// fractional power (Python returns a complex number there; the port has none).
pub fn pow(iv: f64, iw: f64) -> Result<f64, Error> {
    if iw == 0.0 {
        return Ok(1.0); // v**0 is 1, even 0**0 and nan**0
    }
    if iv.is_nan() {
        return Ok(iv);
    }
    if iw.is_nan() {
        return Ok(if iv == 1.0 { 1.0 } else { iw });
    }
    if iw.is_infinite() {
        let av = iv.abs();
        return Ok(if av == 1.0 {
            1.0
        } else if (iw > 0.0) == (av > 1.0) {
            iw.abs()
        } else {
            0.0
        });
    }
    if iv.is_infinite() {
        let odd = is_odd_integer(iw);
        return Ok(if iw > 0.0 {
            if odd {
                iv
            } else {
                iv.abs()
            }
        } else if odd {
            0.0_f64.copysign(iv)
        } else {
            0.0
        });
    }
    if iv == 0.0 {
        let odd = is_odd_integer(iw);
        if iw < 0.0 {
            return Err(Error::ZeroDivision);
        }
        return Ok(if odd { iv } else { 0.0 });
    }
    let mut base = iv;
    let mut negate = false;
    if iv < 0.0 {
        if iw != iw.floor() {
            // Python computes the complex power: |iv|**iw times cos and sin of pi*iw.
            // It raises OverflowError when that magnitude is infinite.
            return Err(if (-iv).powf(iw).is_infinite() { Error::Overflow } else { Error::Complex });
        }
        base = -iv;
        negate = is_odd_integer(iw);
    }
    if base == 1.0 {
        return Ok(if negate { -1.0 } else { 1.0 });
    }
    let mut ix = base.powf(iw);
    if negate {
        ix = -ix;
    }
    if ix.is_infinite() {
        return Err(Error::Overflow);
    }
    Ok(ix)
}

/// `math.exp(x)`: `Overflow` when the result is infinite and `x` is finite.
pub fn exp(x: f64) -> Result<f64, Error> {
    let r = x.exp();
    if r.is_infinite() && x.is_finite() {
        return Err(Error::Overflow);
    }
    Ok(r)
}

/// `repr(x)` (and `str(x)`) of a Python float: the shortest digits that read back as `x`,
/// in positional notation when the decimal exponent is from -4 to 15, else scientific
/// with a sign and at least two exponent digits (`1e+16`, `1e-05`).
#[must_use]
///
/// # Panics
///
/// Never: Rust's `{:e}` always writes an exponent.
pub fn repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let sign = if x < 0.0 { "-" } else { "" };
    // The shortest round-trip length from `{:e}`; then the digits of that length rounded
    // exactly, half to even. Where two shortest strings are equally near (the value ends
    // in a 5 just past them), `{:e}` rounds up and Python's repr to the even digit:
    // 642427059382234.25 is 642427059382234.2 in Python.
    let shortest = format!("{:e}", x.abs());
    let n = shortest.split_once('e').expect("exponent").0.replace('.', "").len();
    let sci = format!("{:.*e}", n - 1, x.abs());
    let (mant, exp) = sci.split_once('e').expect("{:e} always has an exponent");
    let exp: i32 = exp.parse().expect("exponent is an integer");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1; // the value is 0.DIGITS times 10**decpt
    let n = digits.len() as i32;
    if -4 < decpt && decpt <= 16 {
        let body = if decpt <= 0 {
            format!("0.{}{}", "0".repeat((-decpt) as usize), digits)
        } else if decpt >= n {
            format!("{}{}.0", digits, "0".repeat((decpt - n) as usize))
        } else {
            format!("{}.{}", &digits[..decpt as usize], &digits[decpt as usize..])
        };
        format!("{sign}{body}")
    } else {
        let rest = &digits[1..];
        let e = decpt - 1;
        let esign = if e < 0 { '-' } else { '+' };
        if rest.is_empty() {
            format!("{sign}{}e{esign}{:02}", &digits[..1], e.abs())
        } else {
            format!("{sign}{}.{rest}e{esign}{:02}", &digits[..1], e.abs())
        }
    }
}

/// `"%.4f" % x`: four decimals of the exact binary value, rounded half to even; `nan`,
/// `inf` and `-inf` as Python writes them.
#[must_use]
pub fn fixed4(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    format!("{x:.4}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repr_matches_python() {
        let cases = [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (-2.5, "-2.5"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (123_456_789_012_345_678.0, "1.2345678901234568e+17"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e300, "1e+300"),
            (5e-324, "5e-324"),
            (-0.0, "-0.0"),
            (f64::INFINITY, "inf"),
            (f64::NAN, "nan"),
            (0.001, "0.001"),
            (1234.5, "1234.5"),
            (642_427_059_382_234.3, "642427059382234.2"),
        ];
        for (x, want) in cases {
            assert_eq!(repr(x), want, "repr({x:?})");
        }
    }

    #[test]
    fn pow_special_cases() {
        assert_eq!(pow(0.0, -1.0), Err(Error::ZeroDivision));
        assert_eq!(pow(-8.0, 0.5), Err(Error::Complex));
        assert_eq!(pow(-1e300, 2.739), Err(Error::Overflow));
        assert_eq!(pow(10.0, 400.0), Err(Error::Overflow));
        assert_eq!(pow(f64::NAN, 0.0), Ok(1.0));
        assert_eq!(pow(1.0, f64::NAN), Ok(1.0));
        assert_eq!(pow(-1.0, 1e300), Ok(1.0));
        assert_eq!(pow(-2.0, 3.0), Ok(-8.0));
        assert_eq!(pow(f64::NEG_INFINITY, -1.0).map(f64::is_sign_negative), Ok(true));
        assert_eq!(pow(0.5, f64::NEG_INFINITY), Ok(f64::INFINITY));
        assert_eq!(pow(1e-320, 2.0), Ok(0.0));
    }

    #[test]
    fn exp_overflow() {
        assert_eq!(exp(710.0), Err(Error::Overflow));
        assert_eq!(exp(f64::INFINITY), Ok(f64::INFINITY));
        assert_eq!(exp(-1000.0), Ok(0.0));
    }

    #[test]
    fn fixed4_matches_percent_format() {
        assert_eq!(fixed4(0.123_456_78), "0.1235");
        assert_eq!(fixed4(-0.0), "-0.0000");
        assert_eq!(fixed4(0.00005), "0.0001");
        assert_eq!(fixed4(f64::NEG_INFINITY), "-inf");
    }
}
