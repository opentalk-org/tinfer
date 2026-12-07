use std::ops::Range;

use super::attributes::{Attributes, Element, Resolved, TTS, XML, element};
use super::lexer::Attribute;
use super::profile::{Item, Scope};
use super::{Code, Parser, Root, SsmlError, values};
use crate::markup::{Control, Event, Prosody};

/// Which structural elements may appear inside an open element.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Blocks {
    pub paragraph: bool,
    pub sentence: bool,
    pub turn: bool,
}

/// What an open element allows inside it and what its end tag produces.
pub(super) enum Kind {
    Speak,
    /// Paragraphs, sentences and turns, whose edges separate prosodic units.
    Block,
    Scope,
    /// Character data only.
    Text,
    /// No content; the event is emitted at the end tag.
    Empty(Event),
}

pub(super) struct Frame {
    pub kind: Kind,
    /// The tag name as written, which its end tag must repeat.
    pub name: String,
    pub start: usize,
    pub namespaces: Vec<(String, String)>,
    pub blocks: Blocks,
    /// Nothing inside renders before this element closes.
    pub atomic: bool,
    /// Inside a duration-controlled prosody subtree.
    pub timed: bool,
}

impl Parser {
    pub(super) fn start(&mut self, name: &str, attributes: Vec<Attribute>, empty: bool, source: Range<usize>) -> Result<(), SsmlError> {
        let offset = source.start;
        let (declarations, attributes): (Vec<_>, Vec<_>) =
            attributes.into_iter().partition(|attribute| attribute.name == "xmlns" || attribute.name.starts_with("xmlns:"));
        let namespaces = declarations
            .into_iter()
            .map(|declaration| (declaration.name.trim_start_matches("xmlns").trim_start_matches(':').to_owned(), declaration.value))
            .collect::<Vec<_>>();
        let (prefix, local) = split(name);
        let namespace = self.namespace(prefix, &namespaces, offset)?;
        let resolved = attributes.into_iter().map(|attribute| self.resolve(attribute, &namespaces)).collect::<Result<Vec<_>, _>>()?;
        let mut attributes = Attributes(resolved);
        match self.stack.last().map(|frame| &frame.kind) {
            Some(Kind::Empty(_)) => return Err(SsmlError::new(Code::InvalidArgument, offset, "empty elements cannot contain elements")),
            Some(Kind::Text) => return Err(SsmlError::new(Code::InvalidArgument, offset, "this element accepts character data only")),
            _ => {}
        }
        let id = self.id(attributes.take("xml:id"))?;
        let element = element(&namespace, local, attributes, id, offset)?;
        let frame = self.contain(element, name, source.clone(), namespaces, empty)?;
        match empty {
            true => self.close(frame, source.end..source.end),
            false => self.stack.push(frame),
        }
        Ok(())
    }

    /// Checks where the element may appear and opens it.
    fn contain(
        &mut self,
        element: Element,
        name: &str,
        source: Range<usize>,
        namespaces: Vec<(String, String)>,
        empty: bool,
    ) -> Result<Frame, SsmlError> {
        let invalid = |message: &str| Err(SsmlError::new(Code::InvalidArgument, source.start, message));
        let parent = self.stack.last();
        let inherited = parent.map_or(Blocks::default(), |frame| frame.blocks);
        let timed = parent.is_some_and(|frame| frame.timed);
        let start = source.start;
        let mut frame =
            Frame { kind: Kind::Scope, name: name.to_owned(), start, namespaces, blocks: Blocks::default(), atomic: false, timed };
        let scope = match element {
            Element::Scope(Scope::Speak { .. }) if self.root != Root::Before => return invalid("one speak root per document"),
            Element::Scope(scope @ Scope::Speak { .. }) => {
                self.root = Root::Open;
                frame.kind = Kind::Speak;
                frame.blocks = Blocks { paragraph: true, sentence: true, turn: true };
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
            Scope::Paragraph | Scope::Sentence if empty => return invalid("p and s must wrap content"),
            Scope::Paragraph if !inherited.paragraph => return invalid("p is not allowed here"),
            Scope::Sentence if !inherited.sentence => return invalid("s is not allowed here"),
            Scope::Turn { .. } if !inherited.turn => return invalid("tts:turn is not allowed here"),
            Scope::Paragraph => frame.blocks.sentence = true,
            Scope::Turn { .. } => (frame.blocks.paragraph, frame.blocks.sentence) = (true, true),
            Scope::Voice { .. } | Scope::Control(Control::Style(_) | Control::Normalize(_)) => frame.blocks = inherited,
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
        if matches!(scope, Scope::Paragraph | Scope::Sentence | Scope::Turn { .. }) {
            frame.kind = Kind::Block;
            self.boundary();
        }
        self.emit(Item::Open { scope, source });
        Ok(frame)
    }

    fn id(&mut self, attribute: Option<Resolved>) -> Result<Option<String>, SsmlError> {
        let Some(attribute) = attribute else { return Ok(None) };
        if !values::xml_id(&attribute.value) {
            return Err(SsmlError::new(Code::InvalidArgument, attribute.offset, format!("invalid xml:id: {:?}", attribute.value)));
        }
        if !self.ids.insert(attribute.value.clone()) {
            return Err(SsmlError::new(Code::InvalidArgument, attribute.offset, format!("duplicate xml:id: {}", attribute.value)));
        }
        Ok(Some(attribute.value))
    }

    fn resolve(&self, attribute: Attribute, declared: &[(String, String)]) -> Result<Resolved, SsmlError> {
        let (prefix, local) = split(&attribute.name);
        let name = match prefix {
            "" => local.to_owned(),
            prefix => match self.namespace(prefix, declared, attribute.offset)?.as_str() {
                XML => format!("xml:{local}"),
                TTS => format!("tts:{local}"),
                namespace => format!("{{{namespace}}}{local}"),
            },
        };
        Ok(Resolved { name, value: attribute.value, offset: attribute.offset })
    }

    fn namespace(&self, prefix: &str, declared: &[(String, String)], offset: usize) -> Result<String, SsmlError> {
        if prefix == "xml" {
            return Ok(XML.into());
        }
        declared
            .iter()
            .chain(self.stack.iter().rev().flat_map(|frame| frame.namespaces.iter()))
            .find(|(declared, _)| declared == prefix)
            .map(|(_, uri)| uri.clone())
            .ok_or_else(|| SsmlError::new(Code::InvalidArgument, offset, format!("undeclared namespace prefix: {prefix:?}")))
    }
}

fn split(name: &str) -> (&str, &str) {
    name.split_once(':').unwrap_or(("", name))
}
