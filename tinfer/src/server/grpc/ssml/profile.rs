//! SSML structure around the engine's input vocabulary: elements that only shape the
//! document are kept here, every other element is already engine input.

use std::ops::Range;

use super::lexer::Decoded;
use crate::markup::{Control, Event, Language, Source};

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
    /// A dialogue turn. A named voice is a qualified voice id, resolved against the request's
    /// model.
    Turn {
        voice: Source,
        stability: Option<f64>,
    },
    Control(Control),
}
