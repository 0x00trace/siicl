//! Values formatted as Python formats them, for output compared byte for byte with the Python
//! reference: the repr of strings, bytes and floats, the format specifications the reference
//! uses (\`,\`, \`g\`, \`.6f\`, \`#x\`), its rounding, and the order in which a \`collections.Counter\`
//! lists what it counted.

use std::collections::HashMap;
use std::fmt::Write;
use std::hash::Hash;

mod unprintable;
#[cfg(test)]
mod vectors;

/// \`format(n, ",")\`: the digits in groups of three, split by commas.
pub fn commas(n: impl Into<i128>) -> String {
    let n = n.into();
    let digits = n.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 1);
    if n < 0 {
        out.push('-');
    }
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// \`format(n, "#x")\`: lowercase hex after \`0x\`, with a minus sign before it for a negative number.
pub fn hex(n: impl Into<i128>) -> String {
    let n = n.into();
    let sign = if n < 0 { "-" } else { "" };
    format!("{sign}0x{:x}", n.unsigned_abs())
}

/// \`format(n, "x")\`: lowercase hex, with a minus sign for a negative number.
pub fn hex_bare(n: impl Into<i128>) -> String {
    let n = n.into();
    let sign = if n < 0 { "-" } else { "" };
    format!("{sign}{:x}", n.unsigned_abs())
}

/// Python's \`str.isprintable()\` for one character.
pub fn is_printable(c: char) -> bool {
    let c = u32::from(c);
    if c < 0x80 {
        return (0x20..0x7f).contains(&c);
    }
    let table = unprintable::UNPRINTABLE;
    let i = table.partition_point(|&(_, last)| last < c);
    !table.get(i).is_some_and(|&(first, _)| first <= c)
}

/// The quote Python's repr puts around text: a single quote, unless the text holds one and no double
/// quote.
fn quote_for(has_single: bool, has_double: bool) -> char {
    if has_single && !has_double { '"' } else { '\'' }
}

/// \`repr(s)\` of a Python \`str\`.
pub fn repr_str(s: &str) -> String {
    let quote = quote_for(s.contains('\''), s.contains('"'));
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c if u32::from(c) <= 0xff => write!(out, "\\x{:02x}", u32::from(c)).unwrap(),
            c if u32::from(c) <= 0xffff => write!(out, "\\u{:04x}", u32::from(c)).unwrap(),
            c => write!(out, "\\U{:08x}", u32::from(c)).unwrap(),
        }
    }
    out.push(quote);
    out
}

/// \`repr(b)\` of a Python \`bytes\`.
pub fn repr_bytes(b: &[u8]) -> String {
    let quote = quote_for(b.contains(&b'\''), b.contains(&b'"'));
    let mut out = String::with_capacity(b.len() + 3);
    out.push('b');
    out.push(quote);
    for &byte in b {
        match byte {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b if char::from(b) == quote => {
                out.push('\\');
                out.push(quote);
            }
            0x20..0x7f => out.push(char::from(byte)),
            _ => write!(out, "\\x{byte:02x}").unwrap(),
        }
    }
    out.push(quote);
    out
}

/// The sign and the name Python gives a float that is not finite, or None for a finite one.
fn not_finite(x: f64) -> Option<&'static str> {
    if x.is_nan() {
        Some("nan")
    } else if x == f64::INFINITY {
        Some("inf")
    } else if x == f64::NEG_INFINITY {
        Some("-inf")
    } else {
        None
    }
}

/// A float's decimal digits and exponent, from Rust's \`{:e}\` (or \`{:.Ne}\`) form: \`d.ddde-5\` gives
/// the sign, the digits without the point, and the power of ten of the first digit.
fn split_exp(text: &str) -> (bool, String, i32) {
    let (negative, text) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (mantissa, exp) = text.split_once('e').expect("Rust's {:e} form has an e");
    (
        negative,
        mantissa.replace('.', ""),
        exp.parse()
            .expect("Rust's {:e} form has an integer exponent"),
    )
}

/// An exponent as Python writes it: a sign and at least two digits.
fn exponent(exp: i32) -> String {
    let sign = if exp < 0 { '-' } else { '+' };
    format!("e{sign}{:02}", exp.unsigned_abs())
}

/// \`repr(x)\` of a Python \`float\`: the shortest digits that read back as x, in fixed notation from
/// 1e-4 up to below 1e16, else in exponent notation.
pub fn repr_float(x: f64) -> String {
    if let Some(name) = not_finite(x) {
        return name.to_string();
    }
    // Rust's {:e} also gives the shortest digits that read back as x.
    let (negative, digits, exp) = split_exp(&format!("{x:e}"));
    let sign = if negative { "-" } else { "" };
    let point = exp + 1; // digits before the decimal point; Python's decpt
    if !(-4 < point && point <= 16) {
        let (first, rest) = digits.split_at(1);
        let rest = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        return format!("{sign}{first}{rest}{}", exponent(exp));
    }
    let len = digits.len() as i32;
    if point <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-point) as usize))
    } else if point >= len {
        format!("{sign}{digits}{}.0", "0".repeat((point - len) as usize))
    } else {
        let (int, frac) = digits.split_at(point as usize);
        format!("{sign}{int}.{frac}")
    }
}

/// \`format(x, ".Nf")\`: x rounded to \`precision\` decimals, half to even on its exact value.
pub fn fixed(x: f64, precision: usize) -> String {
    match not_finite(x) {
        Some(name) => name.to_string(),
        None => format!("{x:.precision$}"),
    }
}

/// Text without the zeros at the end of its fraction, and without its point when no fraction is left.
fn strip_fraction(text: &str) -> &str {
    if !text.contains('.') {
        return text;
    }
    text.trim_end_matches('0').trim_end_matches('.')
}

/// \`format(x, "g")\`: six significant digits, in fixed notation when the exponent is from -4 to 5,
/// else in exponent notation, without zeros at the end of the fraction.
pub fn format_g(x: f64) -> String {
    const PRECISION: i32 = 6;
    if let Some(name) = not_finite(x) {
        return name.to_string();
    }
    // The exponent after rounding to PRECISION digits, which can carry into the next power of ten.
    let (negative, digits, exp) = split_exp(&format!("{x:.*e}", (PRECISION - 1) as usize));
    if (-4..PRECISION).contains(&exp) {
        let decimals = (PRECISION - 1 - exp) as usize;
        return strip_fraction(&format!("{x:.decimals$}")).to_string();
    }
    let sign = if negative { "-" } else { "" };
    let mantissa = format!("{}.{}", &digits[..1], &digits[1..]);
    format!("{sign}{}{}", strip_fraction(&mantissa), exponent(exp))
}

/// \`round(x)\` of a Python float: the nearest integer, half to even. x must be finite, where Python
/// raises; past the range of i128 the result saturates.
pub fn round_half_even(x: f64) -> i128 {
    x.round_ties_even() as i128
}

/// What a \`collections.Counter\` keeps: a count for each key, in the order the keys came first.
#[derive(Debug, Clone)]
pub struct Counter<K> {
    counts: Vec<(K, u64)>,
    index: HashMap<K, usize>,
}

impl<K> Default for Counter<K> {
    fn default() -> Self {
        Counter {
            counts: Vec::new(),
            index: HashMap::new(),
        }
    }
}

impl<K: Eq + Hash + Clone> Counter<K> {
    pub fn new() -> Self {
        Self::default()
    }

    /// \`counter[key] += n\`.
    pub fn add(&mut self, key: K, n: u64) {
        match self.index.get(&key) {
            Some(&i) => self.counts[i].1 += n,
            None => {
                self.index.insert(key.clone(), self.counts.len());
                self.counts.push((key, n));
            }
        }
    }

    /// \`counter[key]\`.
    pub fn get(&self, key: &K) -> u64 {
        self.index.get(key).map_or(0, |&i| self.counts[i].1)
    }

    pub fn len(&self) -> usize {
        self.counts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// The keys and counts in the order the keys came first.
    pub fn iter(&self) -> impl Iterator<Item = (&K, u64)> {
        self.counts.iter().map(|(k, n)| (k, *n))
    }

    /// \`counter.most_common()\`: the largest count first; equal counts in the order their keys came.
    pub fn most_common(&self) -> Vec<(&K, u64)> {
        let mut out: Vec<(&K, u64)> = self.iter().collect();
        out.sort_by_key(|&(_, n)| std::cmp::Reverse(n)); // a stable sort, as Python's
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commas_group_digits_by_three() {
        // Each value against format(n, ",") in Python 3.14.
        for (n, python) in [
            (0, "0"),
            (7, "7"),
            (999, "999"),
            (1000, "1,000"),
            (123456, "123,456"),
            (1234567, "1,234,567"),
            (-1234, "-1,234"),
            (-999, "-999"),
            (i128::from(u64::MAX), "18,446,744,073,709,551,615"),
        ] {
            assert_eq!(commas(n), python, "{n}");
        }
    }

    #[test]
    fn repr_of_strings_matches_python() {
        for &(s, python) in vectors::REPR_STR {
            assert_eq!(repr_str(s), python, "{s:?}");
        }
    }

    #[test]
    fn printable_characters_are_found_at_both_ends_of_each_range() {
        // The binary search needs ranges in order, apart from each other.
        let table = unprintable::UNPRINTABLE;
        assert!(
            table
                .windows(2)
                .all(|w| w[0].0 <= w[0].1 && w[0].1 + 1 < w[1].0)
        );
        for &(first, last) in table {
            for (c, printable) in [
                (first - 1, true),
                (first, false),
                (last, false),
                (last + 1, true),
            ] {
                if let Some(c) = char::from_u32(c).filter(|&c| u32::from(c) >= 0x80) {
                    assert_eq!(is_printable(c), printable, "{c:?}");
                }
            }
        }
        assert!(
            is_printable(' ') && is_printable('~') && !is_printable('\x7f') && !is_printable('\n')
        );
    }

    #[test]
    fn repr_of_bytes_matches_python() {
        for &(b, python) in vectors::REPR_BYTES {
            assert_eq!(repr_bytes(b), python, "{b:?}");
        }
    }

    #[test]
    fn repr_of_floats_matches_python() {
        for &(x, python) in vectors::REPR_FLOAT {
            assert_eq!(repr_float(x), python, "{x:e}");
        }
    }

    #[test]
    fn format_g_matches_python() {
        for &(x, python) in vectors::FORMAT_G {
            assert_eq!(format_g(x), python, "{x:e}");
        }
    }

    #[test]
    fn fixed_decimals_round_half_to_even_as_python() {
        for &(x, six, padded) in vectors::FIXED_6 {
            assert_eq!(fixed(x, 6), six, "{x:e}");
            assert_eq!(format!("{:>11}", fixed(x, 6)), padded, "{x:e}");
        }
    }

    #[test]
    fn hex_of_negative_numbers_has_the_sign_first() {
        for &(n, alternate, bare) in vectors::HEX {
            assert_eq!(hex(n), alternate, "{n}");
            assert_eq!(hex_bare(n), bare, "{n}");
        }
    }

    #[test]
    fn round_goes_half_to_even() {
        for &(x, python) in vectors::ROUND {
            assert_eq!(round_half_even(x), python, "{x:e}");
        }
    }

    #[test]
    fn most_common_keeps_the_order_of_equal_counts() {
        let mut counter = Counter::new();
        for key in ["b", "a", "c", "a", "d", "b", "e", "c", "f", "a"] {
            counter.add(key, 1);
        }
        let got: Vec<(&str, usize)> = counter
            .most_common()
            .into_iter()
            .map(|(k, n)| (*k, n as usize))
            .collect();
        assert_eq!(got, vectors::MOST_COMMON);
        assert_eq!(
            (counter.get(&"a"), counter.get(&"z"), counter.len()),
            (3, 0, 6)
        );
    }
}
