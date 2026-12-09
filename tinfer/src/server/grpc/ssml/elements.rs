use std::ops::Range;

use super::attributes::{Attributes, Element, element};
use super::lexer::Attribute;
use super::profile::{Item, Scope};
use super::{Code, Parser, Root, SsmlError, values};
use crate::markup::{Control, Event, Prosody};

/// What an open element allows inside it and what its end tag produces.
pub(super) enum Kind {
    Speak,
    /// A turn, whose edges separate prosodic units.
    Block,
    Scope,
    /// Character data only.
    Text,
    /// No content: the event is emitted at its tag, which nothing closes.
    Empty(Event),
}

pub(super) struct Frame {
    pub kind: Kind,
    /// The tag name as written, which its end tag must repeat.
    pub name: String,
    pub start: usize,
    /// Whether a turn may open directly inside.
    pub turns: bool,
    /// Nothing inside renders before this element closes.
    pub atomic: bool,
    /// Inside a duration-controlled prosody subtree.
    pub timed: bool,
}

impl Parser {
    pub(super) fn start(&mut self, name: &str, attributes: Vec<Attribute>, empty: bool, source: Range<usize>) -> Result<(), SsmlError> {
        let offset = source.start;
        let mut attributes = Attributes(attributes);
        match self.stack.last().map(|frame| &frame.kind) {
            Some(Kind::Text) => return Err(SsmlError::new(Code::InvalidArgument, offset, "this element accepts character data only")),
            _ => {}
        }
        let id = self.id(attributes.take("xml:id"))?;
        let element = element(name, attributes, id, offset)?;
        let frame = self.contain(element, name, source.clone())?;
        // An element without content is complete at its tag, with or without the slash.
        match empty || matches!(frame.kind, Kind::Empty(_)) {
            true => self.close(frame, source.end..source.end),
            false => self.stack.push(frame),
        }
        Ok(())
    }

    /// Checks where the element may appear and opens it.
    fn contain(&mut self, element: Element, name: &str, source: Range<usize>) -> Result<Frame, SsmlError> {
        let invalid = |message: &str| Err(SsmlError::new(Code::InvalidArgument, source.start, message));
        let parent = self.stack.last();
        let inherited = parent.is_some_and(|frame| frame.turns);
        let timed = parent.is_some_and(|frame| frame.timed);
        let start = source.start;
        let mut frame = Frame { kind: Kind::Scope, name: name.to_owned(), start, turns: false, atomic: false, timed };
        let scope = match element {
            Element::Scope(Scope::Speak { .. }) if self.root != Root::Before => return invalid("one speak root per document"),
            Element::Scope(scope @ Scope::Speak { .. }) => {
                self.root = Root::Open;
                frame.kind = Kind::Speak;
                frame.turns = true;
                self.emit(Item::Open { scope, source });
                return Ok(frame);
            }
            _ if self.root != Root::Open => return invalid("the root element must be speak"),
            Element::Event(Event::Lexicon { .. }) if self.stack.len() > 1 || self.rendering => {
                return invalid("lexicon declarations must be speak children before any renderable content");
            }
            Element::Event(Event::Lexicon { id, uri }) => {
                self.lexicons.insert(id.clone());
                frame.kind = Kind::Empty(Event::Lexicon { id, uri });
                return Ok(frame);
            }
            Element::Event(Event::Mark(name)) if !self.marks.insert(name.clone()) => return invalid("mark names must be unique"),
            Element::Event(event) => {
                self.rendering = true;
                frame.kind = Kind::Empty(event);
                return Ok(frame);
            }
            Element::Scope(scope) => scope,
        };
        self.rendering = true;
        match &scope {
            Scope::Turn { .. } if !inherited => return invalid("turn is not allowed here"),
            Scope::Voice { .. } | Scope::Control(Control::Style(_) | Control::Normalize(_)) => frame.turns = inherited,
            Scope::Control(Control::Lookup(lexicon)) if !self.lexicons.contains(lexicon) => {
                return invalid("lookup ref must name an earlier lexicon");
            }
            Scope::Control(Control::Prosody(Prosody { rate, duration, .. })) if timed && (rate.is_some() || duration.is_some()) => {
                return invalid("rate and duration are not allowed inside a duration-controlled prosody");
            }
            Scope::Control(Control::Prosody(Prosody { duration: Some(_), .. })) => (frame.atomic, frame.timed) = (true, true),
            Scope::Control(Control::SayAs { .. } | Control::Substitute(_) | Control::Phoneme { .. } | Control::Native(_)) => {
                (frame.kind, frame.atomic) = (Kind::Text, true);
            }
            _ => {}
        }
        if matches!(scope, Scope::Turn { .. }) {
            frame.kind = Kind::Block;
            self.boundary();
        }
        self.emit(Item::Open { scope, source });
        Ok(frame)
    }

    fn id(&mut self, attribute: Option<Attribute>) -> Result<Option<String>, SsmlError> {
        let Some(attribute) = attribute else { return Ok(None) };
        if !values::xml_id(&attribute.value) {
            return Err(SsmlError::new(Code::InvalidArgument, attribute.offset, format!("invalid xml:id: {:?}", attribute.value)));
        }
        if !self.ids.insert(attribute.value.clone()) {
            return Err(SsmlError::new(Code::InvalidArgument, attribute.offset, format!("duplicate xml:id: {}", attribute.value)));
        }
        Ok(Some(attribute.value))
    }
}
