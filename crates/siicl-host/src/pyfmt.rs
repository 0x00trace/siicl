//! Numbers formatted as Python's format specifications format them, for output compared byte for
//! byte with the Python reference.

/// `format(n, ",")`: the digits in groups of three, split by commas.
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

#[cfg(test)]
mod tests {
    use super::commas;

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
}
