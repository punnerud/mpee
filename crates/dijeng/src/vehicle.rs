//! What a map is made for besides the kind of vehicle: its size, and the time
//! of the week. Both decide which of OSM's limits and `:conditional` rules hold.

/// Sizes in metres, weights in tonnes. What isn't given isn't checked.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Vehicle {
    pub height: Option<f32>,
    pub width: Option<f32>,
    pub length: Option<f32>,
    pub weight: Option<f32>,
    pub axleload: Option<f32>,
    /// A goods vehicle over 3.5 tonnes: `hgv=*` holds for it.
    pub hgv: bool,
    /// Day (0 = Monday) and minute of the day.
    pub at: Option<(u32, u32)>,
}

const DAYS: [&str; 7] = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"];

impl Vehicle {
    /// The tags of a road or barrier that hold for this vehicle now; `None` if
    /// it doesn't fit.
    pub fn tags<'a>(&self, tags: impl Iterator<Item = (&'a str, &'a str)>) -> Option<Vec<(&'a str, &'a str)>> {
        let now = self.rules(tags);
        now.iter().all(|(k, v)| self.fits(k, v)).then_some(now)
    }

    /// The tags with `:conditional` ones that hold now in place of the plain
    /// ones they override.
    pub fn rules<'a>(&self, tags: impl Iterator<Item = (&'a str, &'a str)>) -> Vec<(&'a str, &'a str)> {
        let mut now: Vec<(&str, &str)> = tags.collect();
        if *self == Vehicle::default() {
            return now;
        }
        let ruled: Vec<(&str, &str)> = now
            .iter()
            .filter_map(|(k, v)| Some((k.strip_suffix(":conditional")?, self.value(v)?)))
            .collect();
        now.retain(|t| ruled.iter().all(|r| r.0 != t.0));
        now.extend(ruled);
        now
    }

    fn fits(&self, key: &str, value: &str) -> bool {
        let key = if self.hgv { key.strip_suffix(":hgv").unwrap_or(key) } else { key };
        let (own, limit) = match key {
            "maxheight" | "maxheight:physical" => (self.height, metres(value)),
            "maxwidth" | "maxwidth:physical" => (self.width, metres(value)),
            "maxlength" => (self.length, metres(value)),
            "maxweight" | "maxweightrating" => (self.weight, tonnes(value)),
            "maxaxleload" => (self.axleload, tonnes(value)),
            _ => return true,
        };
        own.zip(limit).map_or(true, |(own, limit)| own <= limit)
    }

    /// What `no @ (Mo-Fr 07:00-09:00); 30 @ (weight>7.5)` comes to: the last
    /// value whose condition holds. Conditions we can't tell don't.
    fn value<'a>(&self, rules: &'a str) -> Option<&'a str> {
        let mut depth = 0;
        let rules = rules.split(move |c| {
            depth += (c == '(') as i32 - (c == ')') as i32;
            c == ';' && depth <= 0
        });
        rules
            .filter_map(|rule| rule.split_once('@'))
            .filter(|(_, when)| {
                let when = when.trim().trim_start_matches('(').trim_end_matches(')');
                when.split(" AND ").flat_map(|w| w.split(" and ")).all(|w| self.holds(w.trim()))
            })
            .map(|(value, _)| value.trim())
            .last()
    }

    fn holds(&self, when: &str) -> bool {
        if let Some(i) = when.find(['<', '>']) {
            let own = match when[..i].trim() {
                "weight" | "maxweightrating" | "weightrating" => self.weight,
                "axleload" => self.axleload,
                "height" => self.height,
                "width" => self.width,
                "length" => self.length,
                _ => None,
            };
            let rest = &when[i + 1..];
            let limit = rest.trim_start_matches('=').trim();
            let limit = if when.starts_with(['h', 'l']) || when.starts_with("wi") { metres(limit) } else { tonnes(limit) };
            return own.zip(limit).is_some_and(|(own, limit)| {
                own == limit && rest.starts_with('=') || if when[i..].starts_with('<') { own < limit } else { own > limit }
            });
        }
        let Some((day, minute)) = self.at else { return false };
        let mut open = false;
        for rule in when.split(';') {
            match opens(rule.trim(), day, minute) {
                Some(Some(is)) => open = is,
                Some(None) => {}
                None => return false,
            }
        }
        open
    }
}

/// Whether a rule like `Mo-Fr 07:00-09:00,15:00-17:00` says open (`Some(true)`)
/// or closed, or nothing about this time. `None` if it can't be read.
fn opens(rule: &str, day: u32, minute: u32) -> Option<Option<bool>> {
    if rule == "24/7" {
        return Some(Some(true));
    }
    let mut days = [true; 7];
    let mut times: Vec<(u32, u32)> = Vec::new();
    let mut is = true;
    for word in rule.split_whitespace() {
        if word == "off" || word == "closed" {
            is = false;
        } else if word.starts_with(|c: char| c.is_ascii_digit()) {
            for span in word.split(',').filter(|s| !s.is_empty()) {
                let (from, to) = span.split_once('-')?;
                times.push((clock(from)?, clock(to)?));
            }
        } else {
            days = [false; 7];
            for span in word.trim_end_matches(':').split(',').filter(|s| !s.is_empty()) {
                // Holidays aren't known here, so they are ordinary days.
                if span == "PH" || span == "SH" {
                    continue;
                }
                let of = |d: &str| DAYS.iter().position(|x| *x == d);
                let (from, to) = span.split_once('-').unwrap_or((span, span));
                let (from, to) = (of(from)?, of(to)?);
                (0..7).filter(|i| i <= &((to + 7 - from) % 7)).for_each(|i| days[(from + i) % 7] = true);
            }
        }
    }
    let on = |d: u32| days[d as usize % 7];
    let hit = if times.is_empty() {
        on(day)
    } else {
        times.iter().any(|&(from, to)| {
            if from <= to {
                on(day) && (from..to).contains(&minute)
            } else {
                // Past midnight: the late hours, or the early ones after them.
                on(day) && minute >= from || on(day + 6) && minute < to
            }
        })
    };
    Some(hit.then_some(is))
}

fn clock(v: &str) -> Option<u32> {
    let (h, m) = v.split_once(':')?;
    Some(h.parse::<u32>().ok()? * 60 + m.parse::<u32>().ok()?)
}

/// `Tu 08:30`.
pub fn parse_at(v: &str) -> Option<(u32, u32)> {
    let (day, time) = v.split_once(' ')?;
    let day = DAYS.iter().position(|d| *d == day)? as u32;
    clock(time.trim()).filter(|&m| m < 24 * 60).map(|m| (day, m))
}

fn number(v: &str) -> Option<(f32, &str)> {
    let v = v.trim();
    let end = v.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == ',')).unwrap_or(v.len());
    let n: f32 = v[..end].replace(',', ".").parse().ok()?;
    (n > 0.0).then_some((n, v[end..].trim()))
}

fn metres(v: &str) -> Option<f32> {
    let (n, unit) = number(v)?;
    match unit {
        "" | "m" => Some(n),
        "cm" => Some(n / 100.0),
        "ft" => Some(n * 0.3048),
        _ => {
            // 12'6"
            let inches = unit.strip_prefix('\'')?.trim();
            let inches = if inches.is_empty() { 0.0 } else { number(inches)?.0 };
            Some((n + inches / 12.0) * 0.3048)
        }
    }
}

fn tonnes(v: &str) -> Option<f32> {
    let (n, unit) = number(v)?;
    match unit {
        "" | "t" => Some(n),
        "kg" => Some(n / 1000.0),
        "st" => Some(n * 0.907_185),
        "lbs" | "lb" => Some(n * 0.000_453_592),
        "lt" => Some(n * 1.016_047),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t: &str) -> Vehicle {
        Vehicle { at: parse_at(t), ..Default::default() }
    }

    #[test]
    fn measures() {
        assert_eq!(metres("3,5 m"), Some(3.5));
        assert!((metres("12'6\"").unwrap() - 3.81).abs() < 0.001);
        assert_eq!(tonnes("7500 kg"), Some(7.5));
        assert_eq!((metres("default"), tonnes("none")), (None, None));
    }

    #[test]
    fn limits_hold_for_what_is_known_of_the_vehicle() {
        let truck = Vehicle { height: Some(4.0), weight: Some(18.0), hgv: true, ..Default::default() };
        let fits = |t: &[(&'static str, &'static str)]| truck.tags(t.iter().copied()).is_some();
        assert!(fits(&[("maxheight", "4.0"), ("maxwidth", "2")]));
        assert!(!fits(&[("maxheight", "3.8")]));
        assert!(!fits(&[("maxweight:hgv", "7.5")]));
        assert!(fits(&[("maxheight", "default")]));
        // The condition takes the place of the plain tag.
        assert!(fits(&[("maxweight", "7.5"), ("maxweight:conditional", "20 @ (weight>12)")]));
        assert!(Vehicle::default().tags([("maxheight", "1")].into_iter()).is_some());
    }

    #[test]
    fn times_of_the_week() {
        let rule = "no @ (Mo-Fr 07:00-09:00,15:00-17:00; Sa 08:00-12:00)";
        for (t, held) in [("Tu 08:00", true), ("Tu 09:00", false), ("Fr 16:59", true), ("Sa 08:30", true), ("Su 08:30", false)] {
            assert_eq!(at(t).value(rule).is_some(), held, "{t}");
        }
        let night = "destination @ (Fr,Sa 22:00-06:00)";
        for (t, held) in [("Sa 23:00", true), ("Su 05:00", true), ("Mo 05:00", false), ("Fr 05:00", false)] {
            assert_eq!(at(t).value(night).is_some(), held, "{t}");
        }
        assert_eq!(at("Sa 12:00").value("30 @ (Sa-Mo); 50 @ (11:00-13:00)"), Some("50"));
        assert_eq!(at("We 12:00").value("no @ (Mo-Su 00:00-24:00; We off)"), None);
        // Not told the time, or a rule beyond us: the plain tag holds.
        assert_eq!(Vehicle::default().value(rule), None);
        assert_eq!(at("Tu 08:00").value("no @ (sunset-sunrise)"), None);
        assert_eq!(at("Tu 08:00").value("no @ (Nov-Apr)"), None);
    }

    #[test]
    fn conditions_go_together() {
        let v = Vehicle { weight: Some(12.0), ..at("Tu 08:00") };
        assert_eq!(v.value("no @ (weight>7.5 AND Mo-Fr 07:00-09:00)"), Some("no"));
        assert_eq!(v.value("no @ (weight>12 AND Mo-Fr 07:00-09:00)"), None);
        assert_eq!(v.value("no @ (weight>=12)"), Some("no"));
    }
}
