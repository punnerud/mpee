//! Hints: where a coordinate met the road, so that asking again is free.
//! Opaque to clients, and like OSRM's 112 characters long. One that doesn't
//! belong to this map or coordinate is ignored.

use crate::params::Place;
use dijeng::streets::Snap;

pub const LEN: usize = 112;
const CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

#[derive(Clone, Copy, Debug)]
pub struct Hint {
    pub place: Place,
    pub map: u32,
}

pub fn encode(p: &Place, map: u32) -> String {
    let s = &p.snap;
    let mut b = Vec::with_capacity(84);
    b.extend_from_slice(b"mpee");
    b.extend_from_slice(&map.to_le_bytes());
    for v in [p.input.0, p.input.1, s.lat, s.lon, s.seg as i32, s.node.map_or(-1, |n| n as i32)] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&s.ratio.to_le_bytes());
    b.extend_from_slice(&s.off.to_le_bytes());
    b.push(s.to_a as u8 | (s.to_b as u8) << 1);
    b.resize(84, 0);
    let mut out = String::with_capacity(LEN);
    for c in b.chunks(3) {
        let v = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
        (0..4).for_each(|i| out.push(CHARS[(v >> (18 - 6 * i)) as usize & 63] as char));
    }
    out
}

pub fn decode(text: &[u8]) -> Option<Hint> {
    let mut b = Vec::with_capacity(84);
    for c in text.chunks(4) {
        let mut v = 0u32;
        for &x in c {
            v = v << 6 | CHARS.iter().position(|&y| y == x)? as u32;
        }
        b.extend_from_slice(&v.to_be_bytes()[1..]);
    }
    if b.len() != 84 || &b[..4] != b"mpee" {
        return None;
    }
    let int = |i: usize| i32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    let float = |i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let snap = Snap {
        lat: int(4),
        lon: int(5),
        seg: int(6) as u32,
        node: (int(7) != -1).then_some(int(7) as u32),
        ratio: float(32),
        off: float(40),
        to_a: b[48] & 1 != 0,
        to_b: b[48] & 2 != 0,
    };
    (snap.ratio >= 0.0 && snap.ratio <= 1.0)
        .then(|| Hint { place: Place { input: (int(2), int(3)), snap }, map: int(1) as u32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let snap = Snap { seg: 7, ratio: 0.25, lat: 5, lon: -6, off: 1.5, to_a: true, to_b: false, node: None };
        let text = encode(&Place { input: (1, -2), snap }, 99);
        assert_eq!(text.len(), LEN);
        let h = decode(text.as_bytes()).unwrap();
        assert_eq!((h.map, h.place.input, h.place.snap), (99, (1, -2), snap));
        assert!(decode("A".repeat(LEN).as_bytes()).is_none());
    }
}
