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
        let _ = write!(self.next(), "{v}");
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
        let v = (v * 1e9).round() / 1e9;
        // `+ 0.0` turns -0 into 0.
        let _ = write!(self.next(), "{}", if v.is_finite() { v + 0.0 } else { 0.0 });
        self
    }
    /// One decimal, as OSRM gives times and distances.
    pub fn tenth(&mut self, v: f64) -> &mut Self {
        self.num((v * 10.0).round() / 10.0)
    }
    /// `[longitude, latitude]`.
    pub fn at(&mut self, p: (i32, i32)) -> &mut Self {
        self.open('[').num(p.1 as f64 / 1e6).num(p.0 as f64 / 1e6).close(']')
    }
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
    fn nesting() {
        let mut j = Json::new();
        j.open('{').key("a").open('[').int(1).num(2.50).close(']').key("b").str("x\"\n").key("c").null().close('}');
        assert_eq!(j.text(), r#"{"a":[1,2.5],"b":"x\"\n","c":null}"#);
    }
}
