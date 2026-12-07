//! Incremental parser for the supported subset of the speech.v1 SSML profile. Elements the
//! profile defines but this server does not implement fail as unimplemented; anything outside
//! the profile is invalid.

mod elements;
mod lexer;

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::ops::Range;
use std::time::Duration;

use elements::{Element, Frame};
pub use lexer::{Decoded, Span};
use lexer::{Token, next};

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
    fn new(code: Code, offset: usize, message: impl Into<String>) -> Self {
        Self { code, offset, message: message.into() }
    }
}

/// What the document asks to be spoken, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Text(Decoded),
    /// The voice (None for the configured default) and language for the text that follows.
    Scope {
        voice: Option<String>,
        language: String,
        offset: usize,
    },
    Break {
        time: Duration,
        source: Range<usize>,
    },
    Mark {
        name: String,
        source: Range<usize>,
    },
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
    voice: Option<String>,
    language: String,
    ids: HashSet<String>,
    marks: HashSet<String>,
    /// Text was emitted since the last block boundary, so the next boundary needs a separator.
    pending_separator: bool,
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
            voice: None,
            language: String::new(),
            ids: HashSet::new(),
            marks: HashSet::new(),
            pending_separator: false,
        }
    }

    /// Appends a chunk and returns every item it completes.
    pub fn push(&mut self, chunk: &str) -> Result<Vec<Item>, SsmlError> {
        let end = self.offset + self.pending.len();
        if end + chunk.len() > self.limits.xml_bytes {
            return Err(SsmlError::new(Code::ResourceExhausted, end, "document exceeds the XML size limit"));
        }
        self.pending.push_str(chunk);
        let mut items = Vec::new();
        while !self.pending.is_empty() {
            let Some((token, length)) = next(&self.pending, self.offset, self.offset == 0, &mut self.skip_lf)? else { break };
            let offset = self.offset;
            self.pending.drain(..length);
            self.offset += length;
            self.token(token, offset..self.offset, &mut items)?;
        }
        if self.pending.len() > self.limits.incomplete_markup_bytes {
            return Err(SsmlError::new(Code::ResourceExhausted, self.offset, "incomplete markup exceeds its limit"));
        }
        Ok(items)
    }

    /// A flush must not wait for later input, so any position that needs it is rejected.
    pub fn check_flush(&self) -> Result<(), SsmlError> {
        let end = self.offset + self.pending.len();
        if self.root == Root::Before {
            return Err(SsmlError::new(Code::FailedPrecondition, end, "flush before the root element opens"));
        }
        if !self.pending.is_empty() {
            return Err(SsmlError::new(Code::FailedPrecondition, self.offset, "flush inside incomplete markup"));
        }
        if self.stack.last().is_some_and(|frame| frame.element.is_empty_element()) {
            return Err(SsmlError::new(Code::FailedPrecondition, end, "flush inside an empty element"));
        }
        Ok(())
    }

    pub fn check_finish(&self) -> Result<(), SsmlError> {
        if self.root != Root::Closed || !self.pending.is_empty() {
            let end = self.offset + self.pending.len();
            return Err(SsmlError::new(Code::InvalidArgument, end, "finish requires one closed, well-formed document"));
        }
        Ok(())
    }

    fn token(&mut self, token: Token, source: Range<usize>, items: &mut Vec<Item>) -> Result<(), SsmlError> {
        match token {
            Token::Ignored => Ok(()),
            Token::Text(decoded) => self.text(decoded, source.start, items),
            Token::Start { name, attributes, empty } => {
                if self.root != Root::Open && !(self.root == Root::Before && self.stack.is_empty()) {
                    return Err(SsmlError::new(Code::InvalidArgument, source.start, "content outside the root element"));
                }
                if self.stack.len() >= self.limits.element_depth {
                    return Err(SsmlError::new(Code::ResourceExhausted, source.start, "element depth exceeds its limit"));
                }
                self.start(&name, attributes, empty, source, items)
            }
            Token::End { name } => {
                let frame = self.stack.pop().filter(|frame| frame.name == name);
                let frame =
                    frame.ok_or_else(|| SsmlError::new(Code::InvalidArgument, source.start, format!("unexpected end tag: {name}")))?;
                self.close(frame, source, items);
                Ok(())
            }
        }
    }

    fn text(&mut self, decoded: Decoded, offset: usize, items: &mut Vec<Item>) -> Result<(), SsmlError> {
        let whitespace = decoded.text.chars().all(char::is_whitespace);
        if self.root != Root::Open {
            return match whitespace {
                true => Ok(()),
                false => Err(SsmlError::new(Code::InvalidArgument, offset, "text outside the root element")),
            };
        }
        if self.stack.last().is_some_and(|frame| frame.element.is_empty_element()) {
            return Err(SsmlError::new(Code::InvalidArgument, offset, "empty elements cannot contain text"));
        }
        self.pending_separator |= !whitespace;
        items.push(Item::Text(decoded));
        Ok(())
    }

    /// Paragraphs and sentences are separate prosodic units even when the document puts no
    /// whitespace between them.
    fn boundary(&mut self, items: &mut Vec<Item>) {
        if std::mem::take(&mut self.pending_separator) {
            items.push(Item::Text(Decoded { text: " ".into(), spans: Vec::new() }));
        }
    }

    fn scope(&self, offset: usize) -> Item {
        Item::Scope { voice: self.voice.clone(), language: self.language.clone(), offset }
    }

    fn close(&mut self, frame: Frame, source: Range<usize>, items: &mut Vec<Item>) {
        match frame.element {
            Element::Speak => self.root = Root::Closed,
            Element::Paragraph | Element::Sentence => self.boundary(items),
            Element::Voice | Element::Lang => {}
            Element::Break(time) => items.push(Item::Break { time, source: frame.start..source.end }),
            Element::Mark(name) => items.push(Item::Mark { name, source: frame.start..source.end }),
        }
        if let Some((voice, language)) = frame.restore {
            self.voice = voice;
            self.language = language;
            items.push(self.scope(source.start));
        }
    }
}
