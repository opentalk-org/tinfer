//! Value grammars of the profile's attributes.

use std::fmt;
use std::time::Duration;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

use crate::markup::{Language, Setting, Volume};

/// Largest integer every JSON consumer represents exactly.
const SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// Digits with at most one interior decimal point; no sign or exponent.
fn decimal(text: &str) -> Option<f64> {
    let valid = !text.is_empty()
        && text.chars().all(|character| character.is_ascii_digit() || character == '.')
        && text.matches('.').count() <= 1
        && !text.starts_with('.')
        && !text.ends_with('.');
    valid.then(|| text.parse().ok()).flatten()
}

/// A decimal with an explicit sign, as relative SSML values require.
fn signed(text: &str) -> Option<f64> {
    match text.split_at_checked(1)? {
        ("+", magnitude) => decimal(magnitude),
        ("-", magnitude) => decimal(magnitude).map(|value| -value),
        _ => None,
    }
}

/// A nonnegative decimal followed by `ms` or `s`.
pub fn time(text: &str) -> Option<Duration> {
    let (number, scale) = match text.strip_suffix("ms") {
        Some(number) => (number, 0.001),
        None => (text.strip_suffix('s')?, 1.0),
    };
    decimal(number).and_then(|value| Duration::try_from_secs_f64(value * scale).ok())
}

/// One time, or the two ends of a range written `300ms-500ms`, the lesser first.
pub fn time_range(text: &str) -> Option<(Duration, Duration)> {
    let (min, max) = match text.split_once('-') {
        Some((min, max)) => (time(min)?, time(max)?),
        None => (time(text)?, time(text)?),
    };
    (min <= max).then_some((min, max))
}

/// The kinds of content a `say-as` reads; letters one by one are `spell`'s.
pub fn interpretation(text: &str) -> bool {
    matches!(text, "cardinal" | "ordinal" | "digits" | "date" | "time" | "telephone" | "currency")
}

pub fn positive_time(text: &str) -> Option<Duration> {
    time(text).filter(|duration| !duration.is_zero())
}

/// A positive unsigned percentage, as a multiple of the default rate.
pub fn rate(text: &str) -> Option<Setting> {
    match text {
        "default" => Some(Setting::Default),
        _ => decimal(text.strip_suffix('%')?).filter(|value| *value > 0.0).map(|value| Setting::Relative(value / 100.0)),
    }
}

pub fn pitch(text: &str) -> Option<Setting> {
    match text {
        "default" => Some(Setting::Default),
        _ => signed(text.strip_suffix("st")?).map(Setting::Relative),
    }
}

pub fn volume(text: &str) -> Option<Volume> {
    match text {
        "default" => Some(Volume::Default),
        "silent" => Some(Volume::Silent),
        _ => signed(text.strip_suffix("dB")?).map(Volume::Decibels),
    }
}

/// A finite value in [0, 1].
pub fn fraction(text: &str) -> Option<f64> {
    decimal(text).filter(|value| *value <= 1.0)
}

/// A BCP-47 tag, or `und` for language detection.
pub fn language(text: &str) -> Option<Language> {
    if text == "und" {
        return Some(Language::Detect);
    }
    let mut subtags = text.split('-');
    let primary = subtags.next().expect("split yields one item");
    let valid = (2..=8).contains(&primary.len())
        && primary.chars().all(|character| character.is_ascii_alphabetic())
        && subtags.all(|subtag| (1..=8).contains(&subtag.len()) && subtag.chars().all(|character| character.is_ascii_alphanumeric()));
    valid.then(|| Language::Tag(text.to_owned()))
}

/// An XML name without a colon, as `xml:id` values must be.
pub fn xml_id(text: &str) -> bool {
    let mut characters = text.chars();
    characters.next().is_some_and(|first| first.is_alphabetic() || first == '_')
        && characters.all(|character| character.is_alphanumeric() || matches!(character, '_' | '-' | '.'))
}

/// An immutable asset reference; other URI schemes are never fetched.
pub fn asset(text: &str) -> bool {
    text.strip_prefix("asset:").is_some_and(|id| !id.is_empty() && !id.contains(char::is_whitespace))
}

/// A registered normalizer profile such as `general/1`.
pub fn profile_id(text: &str) -> bool {
    text.split_once('/').is_some_and(|(name, version)| {
        !name.is_empty()
            && name
                .chars()
                .all(|character| character.is_ascii_lowercase() || character.is_ascii_digit() || matches!(character, '-' | '_' | '.'))
            && !version.is_empty()
            && version.chars().all(|character| character.is_ascii_digit())
    })
}

/// An IANA time zone identifier such as `UTC` or `America/Argentina/Buenos_Aires`.
pub fn time_zone(text: &str) -> bool {
    text.starts_with(|first: char| first.is_ascii_uppercase())
        && text.split('/').count() <= 3
        && text.split('/').all(|part| {
            !part.is_empty() && part.chars().all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '+'))
        })
}

/// A calendar date written `YYYY-MM-DD`.
pub fn date(text: &str) -> bool {
    let parts = text.split('-').collect::<Vec<_>>();
    let [year, month, day] = parts[..] else { return false };
    let digits = |part: &str, length: usize| part.len() == length && part.chars().all(|character| character.is_ascii_digit());
    if !digits(year, 4) || !digits(month, 2) || !digits(day, 2) {
        return false;
    }
    let (year, month, day) = (year.parse::<u32>().unwrap(), month.parse::<u32>().unwrap(), day.parse::<u32>().unwrap());
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    (1..=days).contains(&day)
}

/// A provider options namespace such as `urn:speech:provider:vocu:1`.
pub fn urn(text: &str) -> bool {
    text.strip_prefix("urn:").is_some_and(|rest| !rest.is_empty() && !rest.contains(char::is_whitespace))
}

/// A JSON object with no duplicate keys, nonfinite numbers, or integers beyond 2^53 - 1.
pub fn json_object(text: &str) -> Result<Map<String, Value>, String> {
    match serde_json::from_str::<Strict>(text).map_err(|error| error.to_string())? {
        Strict(Value::Object(fields)) => Ok(fields),
        Strict(_) => Err("the value must be a JSON object".into()),
    }
}

struct Strict(Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor).map(Strict)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Value, E> {
        safe(value as f64)?;
        Ok(value.into())
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Value, E> {
        safe(value as f64)?;
        Ok(value.into())
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Value, E> {
        if value.fract() == 0.0 {
            safe(value)?;
        }
        Number::from_f64(value).map(Value::Number).ok_or_else(|| E::custom("nonfinite number"))
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(Strict(item)) = sequence.next_element()? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let Strict(value) = map.next_value()?;
            if fields.insert(key.clone(), value).is_some() {
                return Err(de::Error::custom(format!("duplicate key: {key}")));
            }
        }
        Ok(Value::Object(fields))
    }
}

fn safe<E: de::Error>(value: f64) -> Result<(), E> {
    match value.abs() <= SAFE_INTEGER {
        true => Ok(()),
        false => Err(E::custom("integer beyond 2^53 - 1")),
    }
}
