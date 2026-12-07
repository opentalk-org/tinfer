use std::ops::Range;

use super::{Code, SsmlError};

/// Decoded text and where each part of it came from in the document.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Decoded {
    pub text: String,
    pub spans: Vec<Span>,
}

/// Maps `text` bytes of a decoded string to `source` bytes of the document. An exact span
/// is a verbatim copy, so sub-ranges map byte for byte; any other span (an entity or a
/// normalized line ending) maps as a whole.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Span {
    pub text: Range<usize>,
    pub source: Range<usize>,
    pub exact: bool,
}

pub(super) struct Attribute {
    pub name: String,
    pub value: String,
    pub offset: usize,
}

pub(super) enum Token {
    Text(Decoded),
    Start { name: String, attributes: Vec<Attribute>, empty: bool },
    End { name: String },
    Ignored,
}

/// Longest entity reference this profile accepts, `&#x10FFFF;`.
const ENTITY_BYTES: usize = 10;

/// Lexes the token at the start of `input`, which begins at document byte `offset`.
/// Returns `None` while the token is incomplete. `skip_lf` carries a carriage return
/// that ended the previous text, so a following line feed joins its line ending.
pub(super) fn next(input: &str, offset: usize, document_start: bool, skip_lf: &mut bool) -> Result<Option<(Token, usize)>, SsmlError> {
    if !input.starts_with('<') {
        let (decoded, consumed) = text(input, offset, skip_lf)?;
        return Ok((consumed > 0).then_some((Token::Text(decoded), consumed)));
    }
    *skip_lf = false;
    if let Some(rest) = input.strip_prefix("<!--") {
        return Ok(rest.find("-->").map(|end| (Token::Ignored, 4 + end + 3)));
    }
    if input.starts_with("<?xml ") && document_start {
        return Ok(input.find("?>").map(|end| (Token::Ignored, end + 2)));
    }
    if input.starts_with("<!") || input.starts_with("<?") {
        let incomplete = ["<!--", "<?xml "].iter().any(|prefix| prefix.starts_with(input));
        return match incomplete {
            true => Ok(None),
            false => Err(SsmlError::new(Code::InvalidArgument, offset, "DTDs, CDATA and processing instructions are not allowed")),
        };
    }
    let Some(end) = tag_end(input) else { return Ok(None) };
    let body = &input[1..end];
    let token = match body.strip_prefix('/') {
        Some(name) => {
            let name = name.trim_end();
            check_name(name, offset)?;
            Token::End { name: name.to_owned() }
        }
        None => {
            let empty = body.ends_with('/');
            let body = body.strip_suffix('/').unwrap_or(body);
            let name_end = body.find(char::is_whitespace).unwrap_or(body.len());
            check_name(&body[..name_end], offset)?;
            let attributes = attributes(&body[name_end..], offset + 1 + name_end)?;
            Token::Start { name: body[..name_end].to_owned(), attributes, empty }
        }
    };
    Ok(Some((token, end + 1)))
}

/// Position of the `>` closing a tag, ignoring any inside quoted attribute values.
fn tag_end(input: &str) -> Option<usize> {
    let mut quote = None;
    for (index, character) in input.char_indices() {
        match (quote, character) {
            (None, '"' | '\'') => quote = Some(character),
            (Some(open), _) if open == character => quote = None,
            (None, '>') => return Some(index),
            _ => {}
        }
    }
    None
}

fn check_name(name: &str, offset: usize) -> Result<(), SsmlError> {
    let mut characters = name.chars();
    let valid_start = characters.next().is_some_and(|first| first.is_alphabetic() || first == '_');
    if valid_start && characters.all(|character| character.is_alphanumeric() || "-_.:".contains(character)) {
        return Ok(());
    }
    Err(SsmlError::new(Code::InvalidArgument, offset, format!("invalid XML name: {name:?}")))
}

fn attributes(mut input: &str, mut offset: usize) -> Result<Vec<Attribute>, SsmlError> {
    let mut attributes: Vec<Attribute> = Vec::new();
    loop {
        let trimmed = input.trim_start();
        offset += input.len() - trimmed.len();
        input = trimmed;
        if input.is_empty() {
            return Ok(attributes);
        }
        let start = offset;
        let malformed = move || SsmlError::new(Code::InvalidArgument, start, "malformed attribute");
        let equals = input.find('=').ok_or_else(malformed)?;
        let name = input[..equals].trim_end();
        check_name(name, offset)?;
        let after = input[equals + 1..].trim_start();
        let quote = after.chars().next().filter(|quote| *quote == '"' || *quote == '\'').ok_or_else(malformed)?;
        let close = after[1..].find(quote).ok_or_else(malformed)?;
        let value_offset = offset + (input.len() - after.len()) + 1;
        let value = attribute_value(&after[1..1 + close], value_offset)?;
        if attributes.iter().any(|attribute| attribute.name == name) {
            return Err(SsmlError::new(Code::InvalidArgument, offset, format!("duplicate attribute: {name}")));
        }
        attributes.push(Attribute { name: name.to_owned(), value, offset });
        let consumed = input.len() - after.len() + close + 2;
        offset += consumed;
        input = &input[consumed..];
        if !input.is_empty() && !input.starts_with(char::is_whitespace) {
            return Err(malformed());
        }
    }
}

/// Attribute values decode entities and normalize whitespace characters to spaces, as XML requires.
fn attribute_value(raw: &str, offset: usize) -> Result<String, SsmlError> {
    if let Some(index) = raw.find('<') {
        return Err(SsmlError::new(Code::InvalidArgument, offset + index, "'<' in attribute value"));
    }
    let mut value = String::new();
    let mut rest = raw;
    while let Some(index) = rest.find('&') {
        value.push_str(&rest[..index]);
        let end = rest[index..].find(';').ok_or_else(|| SsmlError::new(Code::InvalidArgument, offset, "unterminated entity"))?;
        value.push(entity(&rest[index + 1..index + end], offset)?);
        rest = &rest[index + end + 1..];
    }
    value.push_str(rest);
    Ok(value.replace(['\t', '\n', '\r'], " "))
}

/// Decodes character data up to the next tag. Stops before an entity that may still be
/// completed by later input.
fn text(input: &str, offset: usize, skip_lf: &mut bool) -> Result<(Decoded, usize), SsmlError> {
    let mut decoded = Decoded::default();
    let mut index = 0;
    while index < input.len() {
        let rest = &input[index..];
        let character = rest.chars().next().expect("index is a char boundary inside input");
        match character {
            '<' => break,
            '&' => {
                let Some(end) = rest.find(';').filter(|end| *end < ENTITY_BYTES) else {
                    if rest.len() < ENTITY_BYTES && !rest.contains(['<', ' ']) {
                        break;
                    }
                    return Err(SsmlError::new(Code::InvalidArgument, offset + index, "unterminated entity"));
                };
                push(&mut decoded, entity(&rest[1..end], offset + index)?, offset + index..offset + index + end + 1, false);
                index += end + 1;
                *skip_lf = false;
                continue;
            }
            '\r' => {
                push(&mut decoded, '\n', offset + index..offset + index + 1, false);
                *skip_lf = true;
            }
            '\n' if *skip_lf => *skip_lf = false,
            _ => {
                push(&mut decoded, character, offset + index..offset + index + character.len_utf8(), true);
                *skip_lf = false;
            }
        }
        index += character.len_utf8();
    }
    Ok((decoded, index))
}

fn push(decoded: &mut Decoded, character: char, source: Range<usize>, exact: bool) {
    let start = decoded.text.len();
    decoded.text.push(character);
    let text = start..decoded.text.len();
    match decoded.spans.last_mut() {
        Some(last) if exact && last.exact && last.text.end == start && last.source.end == source.start => {
            last.text.end = text.end;
            last.source.end = source.end;
        }
        _ => decoded.spans.push(Span { text, source, exact }),
    }
}

fn entity(name: &str, offset: usize) -> Result<char, SsmlError> {
    let invalid = || SsmlError::new(Code::InvalidArgument, offset, format!("unknown entity: &{name};"));
    match name {
        "amp" => Ok('&'),
        "lt" => Ok('<'),
        "gt" => Ok('>'),
        "quot" => Ok('"'),
        "apos" => Ok('\''),
        _ => {
            let code = match name.strip_prefix("#x") {
                Some(hex) => u32::from_str_radix(hex, 16),
                None => name.strip_prefix('#').ok_or_else(invalid)?.parse(),
            };
            code.ok().and_then(char::from_u32).filter(|character| *character != '\0').ok_or_else(invalid)
        }
    }
}
