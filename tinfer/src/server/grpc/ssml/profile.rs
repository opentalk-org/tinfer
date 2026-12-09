//! SSML structure around the engine's input vocabulary: elements that only shape the
//! document are kept here, every other element is already engine input.

use std::ops::Range;

use super::lexer::Decoded;
use crate::markup::{Control, Event, Language};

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
        language: Option<Language>,
    },
    Paragraph,
    Sentence,
    /// A dialogue turn by a `Config.speakers` alias.
    Turn {
        speaker: String,
    },
    /// `name` is an alias or qualified voice id, resolved against the request's configuration.
    Voice {
        name: String,
        stability: Option<f64>,
    },
    Control(Control),
}
