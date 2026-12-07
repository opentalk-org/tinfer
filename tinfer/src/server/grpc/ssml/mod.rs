//! Incremental parser for revision 1 of the speech.v1 SSML profile. It checks every element,
//! attribute value and containment rule of the profile; which features are rendered is
//! decided by the caller.

mod attributes;
mod elements;
mod lexer;
mod profile;
mod values;

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::ops::Range;

use elements::{Frame, Kind};
pub use lexer::{Decoded, Span};
use lexer::{Token, next};
pub use profile::{Event, Item, Language, Scope};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Code {
    InvalidArgument,
    Unimplemented,
    FailedPrecondition,
    ResourceExhausted,
}

/// A rejected document, with the byte offset in the original SSML where it was detected.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SsmlError {
    pub code: Code,
    pub offset: usize,
    pub message: String,
}

impl SsmlError {
    pub fn new(code: Code, offset: usize, message: impl Into<String>) -> Self {
        Self { code, offset, message: message.into() }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub xml_bytes: usize,
    pub incomplete_markup_bytes: usize,
    pub element_depth: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Root {
    Before,
    Open,
    Closed,
}

pub struct Parser {
    limits: Limits,
    /// Unparsed input; it starts at document byte `offset`.
    pending: String,
    offset: usize,
    skip_lf: bool,
    root: Root,
    stack: Vec<Frame>,
    ids: HashSet<String>,
    marks: HashSet<String>,
    lexicons: HashSet<String>,
    /// Renderable content has started, so lexicon declarations may no longer appear.
    rendering: bool,
    /// Text was emitted since the last block boundary, so the next boundary needs a separator.
    pending_separator: bool,
    /// Items for the caller, and items inside an atomic region waiting for it to close.
    ready: Vec<Item>,
    held: Vec<Item>,
}

impl Parser {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            pending: String::new(),
            offset: 0,
            skip_lf: false,
            root: Root::Before,
            stack: Vec::new(),
            ids: HashSet::new(),
            marks: HashSet::new(),
            lexicons: HashSet::new(),
            rendering: false,
            pending_separator: false,
            ready: Vec::new(),
            held: Vec::new(),
        }
    }

    /// Appends a chunk and returns every item it completes.
    pub fn push(&mut self, chunk: &str) -> Result<Vec<Item>, SsmlError> {
        let end = self.offset + self.pending.len();
        if end + chunk.len() > self.limits.xml_bytes {
            return Err(SsmlError::new(Code::ResourceExhausted, end, "document exceeds the XML size limit"));
        }
        self.pending.push_str(chunk);
        while !self.pending.is_empty() {
            let Some((token, length)) = next(&self.pending, self.offset, self.offset == 0, &mut self.skip_lf)? else { break };
            let offset = self.offset;
            self.pending.drain(..length);
            self.offset += length;
            self.token(token, offset..self.offset)?;
        }
        if self.pending.len() > self.limits.incomplete_markup_bytes {
            return Err(SsmlError::new(Code::ResourceExhausted, self.offset, "incomplete markup exceeds its limit"));
        }
        Ok(std::mem::take(&mut self.ready))
    }

    /// A flush must not wait for later input, so any position that needs it is rejected.
    pub fn check_flush(&self) -> Result<(), SsmlError> {
        let end = self.offset + self.pending.len();
        let unsafe_position = match () {
            _ if self.root == Root::Before => Some("flush before the root element opens"),
            _ if !self.pending.is_empty() => Some("flush inside incomplete markup"),
            _ if self.atomic() => Some("flush inside an element that renders only once complete"),
            _ if matches!(self.stack.last().map(|frame| &frame.kind), Some(Kind::Empty(_))) => Some("flush inside an empty element"),
            _ => None,
        };
        match unsafe_position {
            Some(message) => Err(SsmlError::new(Code::FailedPrecondition, end, message)),
            None => Ok(()),
        }
    }

    pub fn check_finish(&self) -> Result<(), SsmlError> {
        if self.root != Root::Closed || !self.pending.is_empty() {
            let end = self.offset + self.pending.len();
            return Err(SsmlError::new(Code::InvalidArgument, end, "finish requires one closed, well-formed document"));
        }
        Ok(())
    }

    fn token(&mut self, token: Token, source: Range<usize>) -> Result<(), SsmlError> {
        match token {
            Token::Ignored => Ok(()),
            Token::Text(decoded) => self.text(decoded, source.start),
            Token::Start { name, attributes, empty } => {
                if self.root == Root::Closed {
                    return Err(SsmlError::new(Code::InvalidArgument, source.start, "content outside the root element"));
                }
                if self.stack.len() >= self.limits.element_depth {
                    return Err(SsmlError::new(Code::ResourceExhausted, source.start, "element depth exceeds its limit"));
                }
                self.start(&name, attributes, empty, source)
            }
            Token::End { name } => {
                let frame = self.stack.pop().filter(|frame| frame.name == name);
                let frame =
                    frame.ok_or_else(|| SsmlError::new(Code::InvalidArgument, source.start, format!("unexpected end tag: {name}")))?;
                self.close(frame, source);
                Ok(())
            }
        }
    }

    fn text(&mut self, decoded: Decoded, offset: usize) -> Result<(), SsmlError> {
        let whitespace = decoded.text.chars().all(char::is_whitespace);
        if self.root != Root::Open {
            return match whitespace {
                true => Ok(()),
                false => Err(SsmlError::new(Code::InvalidArgument, offset, "text outside the root element")),
            };
        }
        if matches!(self.stack.last().map(|frame| &frame.kind), Some(Kind::Empty(_))) {
            return Err(SsmlError::new(Code::InvalidArgument, offset, "empty elements cannot contain text"));
        }
        self.rendering |= !whitespace;
        self.pending_separator |= !whitespace;
        self.emit(Item::Text(decoded));
        Ok(())
    }

    fn atomic(&self) -> bool {
        self.stack.iter().any(|frame| frame.atomic)
    }

    fn emit(&mut self, item: Item) {
        match self.atomic() {
            true => self.held.push(item),
            false => self.ready.push(item),
        }
    }

    /// Paragraphs, sentences and turns are separate prosodic units even when the document
    /// puts no whitespace between them.
    fn boundary(&mut self) {
        if std::mem::take(&mut self.pending_separator) {
            self.emit(Item::Text(Decoded { text: " ".into(), spans: Vec::new() }));
        }
    }

    fn close(&mut self, frame: Frame, source: Range<usize>) {
        if frame.atomic && !self.atomic() {
            let held = std::mem::take(&mut self.held);
            self.ready.extend(held);
        }
        match frame.kind {
            Kind::Empty(event) => self.emit(Item::Event { event, source: frame.start..source.end }),
            Kind::Speak => {
                self.root = Root::Closed;
                self.emit(Item::Close { source });
            }
            Kind::Block => {
                self.boundary();
                self.emit(Item::Close { source });
            }
            Kind::Scope | Kind::Text => self.emit(Item::Close { source }),
        }
    }
}
