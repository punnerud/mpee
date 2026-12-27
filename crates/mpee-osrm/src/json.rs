//! Writing JSON straight into a string; commas are taken care of.

use std::fmt::Write;

pub struct Json {
    out: String,
    /// Whether the next value needs a comma before it.
    comma: bool,
}

impl Json {
    pub fn new() -> Self {
        Json { out: String::new(), comma: false }
    }
    pub fn text(self) -> String {
        self.out
    }
    pub fn finish(self) -> Vec<u8> {
        self.out.into_bytes()
    }

    fn next(&mut self) -> &mut String {
        if self.comma {
            self.out.push(',');
        }
        self.comma = true;
        &mut self.out
    }

    pub fn open(&mut self, bracket: char) -> &mut Self {
        self.next().push(bracket);
        self.comma = false;
        self
    }
    pub fn close(&mut self, bracket: char) -> &mut Self {
        self.out.push(bracket);
        self.comma = true;
        self
    }
    pub fn key(&mut self, k: &str) -> &mut Self {
        let _ = write!(self.next(), "\"{k}\":");
        self.comma = false;
        self
    }
    /// A finished piece of JSON, no comma added.
    pub fn raw(&mut self, text: &str) -> &mut Self {
        self.out.push_str(text);
        self.comma = true;
        self
    }
    pub fn str(&mut self, s: &str) -> &mut Self {
        let out = self.next();
        out.push('"');
        if !s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
            out.push_str(s);
            out.push('"');
            return self;
        }
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
        self
    }
    pub fn int(&mut self, v: i64) -> &mut Self {
        decimal(self.next(), v < 0, v.unsigned_abs(), 0);
        self
    }
    pub fn bool(&mut self, v: bool) -> &mut Self {
        self.next().push_str(if v { "true" } else { "false" });
        self
    }
    pub fn null(&mut self) -> &mut Self {
        self.next().push_str("null");
        self
    }
    /// Up to nine decimals.
    pub fn num(&mut self, v: f64) -> &mut Self {
        let v = if v.is_finite() { v } else { 0.0 };
        // Answers are mostly numbers, so not by way of `write!`.
        let scaled = (v.abs() * 1e9).round();
        if scaled < 1e18 {
            decimal(self.next(), v < 0.0, scaled as u64, 9);
        } else {
            let _ = write!(self.next(), "{v}");
        }
        self
    }
    /// One decimal, as OSRM gives times and distances.
    pub fn tenth(&mut self, v: f64) -> &mut Self {
        self.num((v * 10.0).round() / 10.0)
    }
    /// `[longitude, latitude]`.
    pub fn at(&mut self, p: (i32, i32)) -> &mut Self {
        self.open('[');
        for v in [p.1, p.0] {
            decimal(self.next(), v < 0, v.unsigned_abs() as u64, 6);
        }
        self.close(']')
    }
}

/// Append `v` / 10^`places`, without needless zeros.
fn decimal(out: &mut String, minus: bool, mut v: u64, mut places: usize) {
    if minus && v > 0 {
        out.push('-');
    }
    while places > 0 && v % 10 == 0 {
        v /= 10;
        places -= 1;
    }
    let mut digits = [0u8; 24];
    let mut i = digits.len();
    let end = i;
    while v > 0 || end - i <= places {
        // At least one digit before the point.
        if places > 0 && end - i == places {
            i -= 1;
            digits[i] = b'.';
            places = usize::MAX;
        }
        i -= 1;
        digits[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if places == usize::MAX && v == 0 {
            break;
        }
    }
    out.push_str(std::str::from_utf8(&digits[i..]).unwrap());
}

/// Append a table cell rounded to one decimal, and a comma; `null` if there
/// is no route. Tables are nothing but these, hence by hand.
pub fn tenths(out: &mut Vec<u8>, v: f64) {
    if !v.is_finite() {
        return out.extend_from_slice(b"null,");
    }
    let t = (v * 10.0).round() as u64;
    let mut digits = [0u8; 24];
    let mut i = digits.len() - 1;
    digits[i] = b',';
    if t % 10 != 0 {
        digits[i - 1] = b'0' + (t % 10) as u8;
        digits[i - 2] = b'.';
        i -= 2;
    }
    let mut whole = t / 10;
    loop {
        i -= 1;
        digits[i] = b'0' + (whole % 10) as u8;
        whole /= 10;
        if whole == 0 {
            break;
        }
    }
    out.extend_from_slice(&digits[i..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells() {
        let mut out = Vec::new();
        for v in [0.0, 0.04, 0.05, 12.0, 1234.56, f64::INFINITY] {
            tenths(&mut out, v);
        }
        assert_eq!(std::str::from_utf8(&out).unwrap(), "0,0,0.1,12,1234.6,null,");
    }

    #[test]
    fn numbers() {
        let num = |v: f64| {
            let mut j = Json::new();
            j.num(v);
            j.text()
        };
        for (v, t) in [
            (0.0, "0"), (-0.0, "0"), (1.0, "1"), (10.0, "10"), (0.1, "0.1"), (-0.25, "-0.25"), (120.5, "120.5"),
            (1e-9, "0.000000001"), (1e-10, "0"), (0.05, "0.05"), (-7.000001, "-7.000001"), (2e9, "2000000000"),
            (1.5e10, "15000000000"), (f64::NAN, "0"), (f64::INFINITY, "0"),
        ] {
            assert_eq!(num(v), t, "{v:?}");
        }
        for i in 0..20000 {
            let v = (i as f64 * 77.123_457 - 5e5) / 10f64.powi(i % 7);
            let v = (v * 1e9).round() / 1e9;
            assert_eq!(num(v).parse::<f64>().unwrap(), v);
        }
        let mut j = Json::new();
        j.open('[').int(0).int(-12).int(i64::MAX).at((-5, 7_400_000)).close(']');
        assert_eq!(j.text(), "[0,-12,9223372036854775807,[7.4,-0.000005]]");
    }

    #[test]
    fn nesting() {
        let mut j = Json::new();
        j.open('{').key("a").open('[').int(1).num(2.50).close(']').key("b").str("x\"\n").key("c").null().close('}');
        assert_eq!(j.text(), r#"{"a":[1,2.5],"b":"x\"\n","c":null}"#);
    }
}
