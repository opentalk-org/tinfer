mod examples;
mod parsing;
mod validation;

use super::{Item, Limits, Parser, Span, SsmlError};

const LIMITS: Limits = Limits { xml_bytes: 1 << 20, incomplete_markup_bytes: 1 << 12, element_depth: 16 };
const OPEN: &str = r#"<speak xmlns="http://www.w3.org/2001/10/synthesis" xmlns:tts="urn:speech:tts:1" version="1.1" xml:lang="en-US">"#;

fn document(body: &str) -> String {
    format!("{OPEN}{body}</speak>")
}

fn parse(chunks: &[&str]) -> Result<Vec<Item>, SsmlError> {
    let mut parser = Parser::new(LIMITS);
    let mut items = Vec::new();
    for chunk in chunks {
        items.extend(parser.push(chunk)?);
    }
    parser.check_finish()?;
    Ok(merge_text(items))
}

/// Chunk boundaries split text arbitrarily; joined text must not depend on them.
fn merge_text(items: Vec<Item>) -> Vec<Item> {
    let mut merged: Vec<Item> = Vec::new();
    for item in items {
        match (merged.last_mut(), item) {
            (Some(Item::Text(previous)), Item::Text(next)) => {
                let base = previous.text.len();
                previous.text.push_str(&next.text);
                for span in next.spans {
                    let span = Span { text: span.text.start + base..span.text.end + base, ..span };
                    match previous.spans.last_mut() {
                        Some(last)
                            if last.exact && span.exact && last.text.end == span.text.start && last.source.end == span.source.start =>
                        {
                            last.text.end = span.text.end;
                            last.source.end = span.source.end;
                        }
                        _ => previous.spans.push(span),
                    }
                }
            }
            (_, item) => merged.push(item),
        }
    }
    merged
}

fn error(chunks: &[&str]) -> SsmlError {
    parse(chunks).unwrap_err()
}

fn texts(items: &[Item]) -> String {
    items.iter().filter_map(|item| if let Item::Text(decoded) = item { Some(decoded.text.as_str()) } else { None }).collect()
}

/// Every way of cutting the document in two, and one chunk per character, must parse
/// exactly like the whole document.
fn assert_split_invariant(source: &str) -> Vec<Item> {
    let whole = parse(&[source]).unwrap();
    for (split, _) in source.char_indices().skip(1) {
        assert_eq!(parse(&[&source[..split], &source[split..]]).unwrap(), whole, "split at byte {split}");
    }
    let pieces = source.char_indices().map(|(index, character)| &source[index..index + character.len_utf8()]).collect::<Vec<_>>();
    assert_eq!(parse(&pieces).unwrap(), whole);
    whole
}
