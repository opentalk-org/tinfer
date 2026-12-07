//! The parsed form of every element in revision 1 of the SSML profile. The parser fills in
//! all of it; which parts this server renders is decided after parsing.
#![allow(dead_code, reason = "the profile is parsed in full while the server renders a subset of it")]

use std::ops::Range;
use std::time::Duration;

use serde_json::{Map, Value};

use super::lexer::Decoded;

/// What the document asks for, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Text(Decoded),
    /// A scope opens at its start tag; it lasts until the matching `Close`.
    Open {
        scope: Scope,
        source: Range<usize>,
    },
    /// The innermost open scope closes; `source` is its end tag.
    Close {
        source: Range<usize>,
    },
    /// An empty element at its position in the text.
    Event {
        event: Event,
        source: Range<usize>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Scope {
    Speak {
        language: Language,
    },
    Paragraph,
    Sentence,
    Turn {
        speaker: String,
    },
    Voice {
        name: String,
        stability: Option<f64>,
    },
    Lang {
        language: Language,
    },
    Prosody(Prosody),
    Emphasis(Level),
    Lookup {
        lexicon: String,
    },
    Style(Style),
    Normalize(Normalize),
    Options {
        schema: String,
        value: Map<String, Value>,
    },
    /// Character-data-only elements; their text renders only once they close.
    SayAs {
        interpret_as: String,
        format: Option<String>,
        detail: Option<String>,
    },
    Sub {
        alias: String,
    },
    Phoneme {
        alphabet: String,
        ph: String,
    },
    Native {
        dialect: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Break { time: Option<Duration>, strength: Option<Strength> },
    Mark(String),
    Pause { min: Duration, max: Duration },
    Audio { src: String },
    Lexicon { id: String, uri: String },
    Do(Action),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Language {
    /// `und`: the model detects the language.
    Detect,
    Tag(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Setting {
    Default,
    /// Rate as a multiple of the default; pitch in semitones from the enclosing level.
    Relative(f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Volume {
    Default,
    /// No audible output with unchanged timing.
    Silent,
    Decibels(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prosody {
    pub rate: Option<Setting>,
    pub pitch: Option<Setting>,
    pub volume: Option<Volume>,
    pub duration: Option<Duration>,
    /// Allowed deviation from `duration`; absent makes the duration a soft target.
    pub tolerance: Option<Duration>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Strong,
    Moderate,
    None,
    Reduced,
}

/// Prosodic boundary strengths; they are not pause lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strength {
    None,
    ExtraWeak,
    Weak,
    Medium,
    Strong,
    ExtraStrong,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Style {
    pub name: Option<String>,
    pub strength: Option<f64>,
    pub prompt: Option<String>,
    pub preset: Option<String>,
    pub reference: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Verbatim,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DateOrder {
    Dmy,
    Mdy,
    Ymd,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Normalize {
    pub mode: Mode,
    pub profile: Option<String>,
    pub locale: Option<String>,
    pub date_order: Option<DateOrder>,
    pub time_zone: Option<String>,
    pub reference_date: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Action {
    pub kind: String,
    pub prompt: Option<String>,
    /// The vocalization's exact transcript.
    pub text: Option<String>,
    /// Alphabet and phonemes of the vocalization.
    pub phonemes: Option<(String, String)>,
}
