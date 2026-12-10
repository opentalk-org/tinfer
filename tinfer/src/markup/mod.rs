//! The engine's input vocabulary. Frontends translate their protocol into it; which inputs a
//! stream can render is decided once, in `features`.

mod features;
#[cfg(test)]
mod tests;

use std::time::Duration;

use serde_json::{Map, Value};

pub use features::{Feature, Handling, MAX_BREAK, Resolution, match_language};

/// One step of a stream's input, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Text(String),
    /// Applies to the input up to the matching `Close`.
    Open(Control),
    Close,
    Event(Event),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Control {
    /// The voice of a turn.
    Voice(Source),
    Language(Language),
    /// Speaks the alias in place of the enclosed text.
    Substitute(String),
    SayAs {
        interpret_as: String,
        format: Option<String>,
        detail: Option<String>,
    },
    /// Says the enclosed text letter by letter.
    Spell,
    Phoneme {
        alphabet: String,
        ph: String,
    },
    /// Applies the stored lexicon with this id.
    Lookup(String),
    Normalize(Normalize),
    Prosody(Prosody),
    /// Stress in [0, 1]: one half is the unmarked stress, less takes stress away.
    Emphasis(f64),
    Style(Style),
    /// Delivery consistency in [0, 1].
    Stability(f64),
    Options {
        schema: String,
        value: Map<String, Value>,
    },
}

/// What a voice or a style is asked for by: exactly one way.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    /// A name the model lists.
    Name(String),
    /// A description in words.
    Prompt(String),
    /// A reference recording, as an asset URI.
    Reference(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A pause of `time`; without one, the pause of a sentence break.
    Break {
        time: Option<Duration>,
    },
    /// A pause of one length within the range.
    Pause {
        min: Duration,
        max: Duration,
    },
    Mark(String),
    Action(Action),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Language {
    /// The model detects the language.
    Detect,
    /// A BCP-47 tag.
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
    /// A soft target for the length of the content.
    pub duration: Option<Duration>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Style {
    pub source: Source,
    pub strength: Option<f64>,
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

/// A non-speech sound, asked for in exactly one way.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// A sound the model lists.
    Name(String),
    /// A description in words.
    Prompt(String),
    /// The sound written out.
    Text(String),
    Phonemes {
        alphabet: String,
        ph: String,
    },
}
