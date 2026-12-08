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
    /// A voice id of the stream's model.
    Voice(String),
    Language(Language),
    /// Speaks the alias in place of the enclosed text.
    Substitute(String),
    SayAs {
        interpret_as: String,
        format: Option<String>,
        detail: Option<String>,
    },
    Phoneme {
        alphabet: String,
        ph: String,
    },
    /// Applies the declared lexicon with this id.
    Lookup(String),
    Normalize(Normalize),
    Prosody(Prosody),
    Emphasis(Level),
    Style(Style),
    /// Delivery consistency in [0, 1].
    Stability(f64),
    Options {
        schema: String,
        value: Map<String, Value>,
    },
    /// Model-native input in the named dialect; the enclosed text is that input.
    Native(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A pause of `time` and/or a prosodic boundary of `strength`; neither asks for a strong boundary.
    Break {
        time: Option<Duration>,
        strength: Option<Strength>,
    },
    /// A pause of one length within the range.
    Pause {
        min: Duration,
        max: Duration,
    },
    Mark(String),
    Action(Action),
    /// An immutable audio asset.
    Audio(String),
    Lexicon {
        id: String,
        uri: String,
    },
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
