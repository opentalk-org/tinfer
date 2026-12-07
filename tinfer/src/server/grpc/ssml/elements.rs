use std::ops::Range;
use std::time::Duration;

use super::lexer::Attribute;
use super::{Code, Item, Parser, Root, SsmlError};

const SSML: &str = "http://www.w3.org/2001/10/synthesis";
const TTS: &str = "urn:speech:tts:1";
const XML: &str = "http://www.w3.org/XML/1998/namespace";

/// Profile elements this server does not implement.
const UNSUPPORTED_SSML: [&str; 8] = ["prosody", "emphasis", "say-as", "sub", "phoneme", "lexicon", "lookup", "audio"];
const UNSUPPORTED_TTS: [&str; 7] = ["style", "normalize", "turn", "do", "pause", "options", "native"];

pub(super) enum Element {
    Speak,
    Paragraph,
    Sentence,
    Voice,
    Lang,
    Break(Duration),
    Mark(String),
}

impl Element {
    pub fn is_empty_element(&self) -> bool {
        matches!(self, Self::Break(_) | Self::Mark(_))
    }
}

pub(super) struct Frame {
    pub element: Element,
    /// The tag name as written, which its end tag must repeat.
    pub name: String,
    pub start: usize,
    pub namespaces: Vec<(String, String)>,
    /// Voice and language to restore when the element closes.
    pub restore: Option<(Option<String>, String)>,
}

/// An attribute resolved to its namespace URI ("" for none) and local name.
struct Resolved {
    namespace: String,
    local: String,
    value: String,
    offset: usize,
}

impl Parser {
    pub(super) fn start(
        &mut self,
        name: &str,
        attributes: Vec<Attribute>,
        empty: bool,
        source: Range<usize>,
        items: &mut Vec<Item>,
    ) -> Result<(), SsmlError> {
        let offset = source.start;
        let (declarations, attributes): (Vec<_>, Vec<_>) =
            attributes.into_iter().partition(|attribute| attribute.name == "xmlns" || attribute.name.starts_with("xmlns:"));
        let namespaces = declarations
            .into_iter()
            .map(|declaration| (declaration.name.trim_start_matches("xmlns").trim_start_matches(':').to_owned(), declaration.value))
            .collect::<Vec<_>>();
        let (prefix, local) = split(name);
        let namespace = self.namespace(prefix, &namespaces, offset)?;
        let attributes = attributes
            .into_iter()
            .map(|attribute| {
                let (prefix, local) = split(&attribute.name);
                let namespace = match prefix {
                    "" => String::new(),
                    prefix => self.namespace(prefix, &namespaces, attribute.offset)?,
                };
                Ok(Resolved { namespace, local: local.to_owned(), value: attribute.value, offset: attribute.offset })
            })
            .collect::<Result<Vec<_>, SsmlError>>()?;
        if self.stack.last().is_some_and(|frame| frame.element.is_empty_element()) {
            return Err(SsmlError::new(Code::InvalidArgument, offset, "empty elements cannot contain elements"));
        }
        let element = self.element(&namespace, local, &attributes, empty, offset)?;
        let mut restore = None;
        match &element {
            Element::Speak => {
                self.root = Root::Open;
                self.language = value(&attributes, XML, "lang").expect("speak requires xml:lang").to_owned();
                items.push(self.scope(offset));
            }
            Element::Paragraph | Element::Sentence => self.boundary(items),
            Element::Voice => {
                restore = Some((self.voice.clone(), self.language.clone()));
                self.voice = Some(value(&attributes, "", "name").expect("voice requires name").to_owned());
                items.push(self.scope(offset));
            }
            Element::Lang => {
                restore = Some((self.voice.clone(), self.language.clone()));
                self.language = value(&attributes, XML, "lang").expect("lang requires xml:lang").to_owned();
                items.push(self.scope(offset));
            }
            Element::Break(_) | Element::Mark(_) => {}
        }
        let frame = Frame { element, name: name.to_owned(), start: offset, namespaces, restore };
        match empty {
            true => self.close(frame, source, items),
            false => self.stack.push(frame),
        }
        Ok(())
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

    fn element(&mut self, namespace: &str, local: &str, attributes: &[Resolved], empty: bool, offset: usize) -> Result<Element, SsmlError> {
        let invalid = |message: String| Err(SsmlError::new(Code::InvalidArgument, offset, message));
        let unsupported = |message: String| Err(SsmlError::new(Code::Unimplemented, offset, message));
        match (namespace, local) {
            (SSML, local) if UNSUPPORTED_SSML.contains(&local) => return unsupported(format!("SSML element is not supported: {local}")),
            (TTS, local) if UNSUPPORTED_TTS.contains(&local) => return unsupported(format!("tts element is not supported: {local}")),
            (SSML, "speak" | "p" | "s" | "voice" | "lang" | "break" | "mark") => {}
            (namespace, local) => return invalid(format!("element is not in the profile: {{{namespace}}}{local}")),
        }
        let in_root = self.root == Root::Open;
        let inside = |test: fn(&Element) -> bool| self.stack.iter().any(|frame| test(&frame.element));
        let element = match local {
            "speak" if in_root || self.root == Root::Closed => return invalid("one speak root per document".into()),
            "speak" => {
                self.check(attributes, &["version", "xml:lang", "xml:id"], &[])?;
                if value(attributes, "", "version") != Some("1.1") {
                    return invalid("speak requires version=\"1.1\"".into());
                }
                language(value(attributes, XML, "lang"), offset)?;
                Element::Speak
            }
            _ if !in_root => return invalid("the root element must be speak".into()),
            "p" | "s" if empty => return invalid(format!("{local} must wrap content")),
            "p" if inside(|element| matches!(element, Element::Paragraph | Element::Sentence | Element::Lang)) => {
                return invalid("p cannot appear inside p, s or lang".into());
            }
            "s" if inside(|element| matches!(element, Element::Sentence | Element::Lang)) => {
                return invalid("s cannot appear inside s or lang".into());
            }
            "p" | "s" => {
                self.check(attributes, &["xml:id"], &[])?;
                if local == "p" { Element::Paragraph } else { Element::Sentence }
            }
            "voice" => {
                self.check(attributes, &["name", "xml:id"], &["tts:stability"])?;
                value(attributes, "", "name").filter(|name| !name.is_empty()).ok_or_else(|| missing("name", offset))?;
                Element::Voice
            }
            "lang" => {
                self.check(attributes, &["xml:lang", "xml:id"], &[])?;
                language(value(attributes, XML, "lang"), offset)?;
                Element::Lang
            }
            "break" => {
                self.check(attributes, &["time", "xml:id"], &["strength"])?;
                let time = value(attributes, "", "time").ok_or_else(|| {
                    SsmlError::new(Code::Unimplemented, offset, "break without time requests a boundary strength, which is not supported")
                })?;
                Element::Break(
                    duration(time).ok_or_else(|| SsmlError::new(Code::InvalidArgument, offset, format!("invalid break time: {time}")))?,
                )
            }
            "mark" => {
                self.check(attributes, &["name", "xml:id"], &[])?;
                let name = value(attributes, "", "name").filter(|name| !name.is_empty()).ok_or_else(|| missing("name", offset))?;
                if !self.marks.insert(name.to_owned()) {
                    return invalid(format!("duplicate mark name: {name}"));
                }
                Element::Mark(name.to_owned())
            }
            _ => unreachable!("supported elements are matched above"),
        };
        Ok(element)
    }

    /// Rejects attributes outside `allowed`; `unsupported` ones are in the profile but not implemented.
    fn check(&mut self, attributes: &[Resolved], allowed: &[&str], unsupported: &[&str]) -> Result<(), SsmlError> {
        for attribute in attributes {
            let name = match attribute.namespace.as_str() {
                "" => attribute.local.clone(),
                XML => format!("xml:{}", attribute.local),
                TTS => format!("tts:{}", attribute.local),
                namespace => format!("{{{namespace}}}{}", attribute.local),
            };
            if unsupported.contains(&name.as_str()) {
                return Err(SsmlError::new(Code::Unimplemented, attribute.offset, format!("attribute is not supported: {name}")));
            }
            if !allowed.contains(&name.as_str()) {
                return Err(SsmlError::new(Code::InvalidArgument, attribute.offset, format!("attribute is not allowed here: {name}")));
            }
            if name == "xml:id" && !self.ids.insert(attribute.value.clone()) {
                return Err(SsmlError::new(Code::InvalidArgument, attribute.offset, format!("duplicate xml:id: {}", attribute.value)));
            }
        }
        Ok(())
    }
}

fn split(name: &str) -> (&str, &str) {
    name.split_once(':').unwrap_or(("", name))
}

fn value<'a>(attributes: &'a [Resolved], namespace: &str, local: &str) -> Option<&'a str> {
    attributes
        .iter()
        .find(|attribute| attribute.namespace == namespace && attribute.local == local)
        .map(|attribute| attribute.value.as_str())
}

fn missing(attribute: &str, offset: usize) -> SsmlError {
    SsmlError::new(Code::InvalidArgument, offset, format!("missing required attribute: {attribute}"))
}

fn language(tag: Option<&str>, offset: usize) -> Result<(), SsmlError> {
    let tag = tag.ok_or_else(|| missing("xml:lang", offset))?;
    if tag == "und" {
        return Err(SsmlError::new(Code::Unimplemented, offset, "language detection (xml:lang=\"und\") is not supported"));
    }
    let mut subtags = tag.split('-');
    let primary = subtags.next().expect("split yields one item");
    let valid = (2..=8).contains(&primary.len())
        && primary.chars().all(|character| character.is_ascii_alphabetic())
        && subtags.all(|subtag| (1..=8).contains(&subtag.len()) && subtag.chars().all(|character| character.is_ascii_alphanumeric()));
    match valid {
        true => Ok(()),
        false => Err(SsmlError::new(Code::InvalidArgument, offset, format!("invalid language tag: {tag}"))),
    }
}

/// A nonnegative decimal followed by `ms` or `s`.
fn duration(time: &str) -> Option<Duration> {
    let (number, scale) = match time.strip_suffix("ms") {
        Some(number) => (number, 0.001),
        None => (time.strip_suffix('s')?, 1.0),
    };
    let valid = !number.is_empty()
        && number.chars().all(|character| character.is_ascii_digit() || character == '.')
        && number.matches('.').count() <= 1
        && !number.starts_with('.')
        && !number.ends_with('.');
    valid.then(|| number.parse::<f64>().ok()).flatten().map(|value| Duration::from_secs_f64(value * scale))
}
