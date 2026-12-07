use std::time::Duration;

use super::{Code, Decoded, Item, Limits, Parser, Span, SsmlError};

const LIMITS: Limits = Limits { xml_bytes: 1 << 20, incomplete_markup_bytes: 1 << 12, element_depth: 16 };
const OPEN: &str = r#"<speak xmlns="http://www.w3.org/2001/10/synthesis" version="1.1" xml:lang="en-US">"#;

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

#[test]
fn text_maps_to_its_original_bytes() {
    let source = document("Zażółć &amp; jaźń");
    let items = parse(&[&source]).unwrap();
    let start = OPEN.len();

    assert_eq!(items[0], Item::Scope { voice: None, language: "en-US".into(), offset: 0 });
    let Item::Text(decoded) = &items[1] else { panic!("expected text") };
    assert_eq!(decoded.text, "Zażółć & jaźń");
    assert_eq!(decoded.spans[1], Span { text: 11..12, source: start + 11..start + 16, exact: false });
    assert_eq!(&source[decoded.spans[2].source.clone()], " jaźń");
}

#[test]
fn every_split_point_parses_like_the_whole_document() {
    let source = document(
        "<!-- note -->\r\n<p><s>Dzień &#x105; dobry.</s><s>Again</s></p><voice name=\"alice\">Hi <lang xml:lang=\"pl\">cześć</lang> \
         <break time=\"250ms\"/><mark name=\"m1\"/>there</voice>",
    );
    let whole = parse(&[&source]).unwrap();
    for (split, _) in source.char_indices().skip(1) {
        assert_eq!(parse(&[&source[..split], &source[split..]]).unwrap(), whole, "split at byte {split}");
    }
    let pieces = source.char_indices().map(|(index, character)| &source[index..index + character.len_utf8()]).collect::<Vec<_>>();
    assert_eq!(parse(&pieces).unwrap(), whole);

    assert_eq!(texts(&whole), "\nDzień ą dobry. Again Hi cześć there");
    let marks = whole.iter().filter_map(|item| if let Item::Mark { name, source: range } = item { Some((name, range)) } else { None });
    let (name, range) = marks.clone().next().unwrap();
    assert_eq!((name.as_str(), &source[range.clone()]), ("m1", "<mark name=\"m1\"/>"));
    assert!(whole.contains(&Item::Break {
        time: Duration::from_millis(250),
        source: source.find("<break").unwrap()..source.find("<mark").unwrap()
    }));
    let scopes = whole.iter().filter(|item| matches!(item, Item::Scope { .. })).collect::<Vec<_>>();
    let languages = scopes
        .iter()
        .map(|item| if let Item::Scope { voice, language, .. } = item { (voice.as_deref(), language.as_str()) } else { unreachable!() });
    assert_eq!(
        languages.collect::<Vec<_>>(),
        [(None, "en-US"), (Some("alice"), "en-US"), (Some("alice"), "pl"), (Some("alice"), "en-US"), (None, "en-US")]
    );
}

#[test]
fn unsafe_flush_points_fail_immediately() {
    let mut parser = Parser::new(LIMITS);
    assert_eq!(parser.check_flush().unwrap_err().code, Code::FailedPrecondition);
    parser.push(OPEN).unwrap();
    parser.check_flush().unwrap();
    parser.push("<voice name=\"a\">Hello").unwrap();
    parser.check_flush().unwrap();
    parser.push(" &am").unwrap();
    assert_eq!(parser.check_flush().unwrap_err().code, Code::FailedPrecondition);
    parser.push("p; <voice na").unwrap();
    assert_eq!(parser.check_flush().unwrap_err().code, Code::FailedPrecondition);
    parser.push("me=\"b\"><break time=\"1s\">").unwrap();
    assert_eq!(parser.check_flush().unwrap_err().code, Code::FailedPrecondition);
}

#[test]
fn profile_features_outside_this_server_are_unimplemented() {
    let style =
        "<speak xmlns=\"http://www.w3.org/2001/10/synthesis\" xmlns:tts=\"urn:speech:tts:1\" version=\"1.1\" xml:lang=\"en-US\"><voice na";
    let failure = error(&[style, "me=\"alice\"><tts:style name=\"calm\">Hel", "lo</tts:style></voice></speak>"]);
    assert_eq!((failure.code, failure.offset), (Code::Unimplemented, style.len() + "me=\"alice\">".len()));

    for body in ["<prosody rate=\"80%\">slow</prosody>", "<break strength=\"weak\"/>", "<break/>", "<lang xml:lang=\"und\">x</lang>"] {
        assert_eq!(error(&[&document(body)]).code, Code::Unimplemented, "{body}");
    }
}

#[test]
fn malformed_documents_are_invalid() {
    let cases = [
        document("<blink>x</blink>"),
        document("<break time=\"1s\">x</break>"),
        document("<mark name=\"a\"/><mark name=\"a\"/>"),
        document("<p/>"),
        document("<s><p>x</p></s>"),
        document("<voice>x</voice>"),
        document("<break time=\"-1s\"/>"),
        document("&nbsp;"),
        document("x</voice>"),
        format!("{}<speak/>", document("x")),
        format!("{} trailing", document("x")),
        "<speak version=\"1.1\" xml:lang=\"en\">x</speak>".into(),
        format!("<!DOCTYPE speak>{}", document("x")),
    ];
    for case in cases {
        assert_eq!(error(&[&case]).code, Code::InvalidArgument, "{case}");
    }
    assert_eq!(error(&[OPEN, "unclosed"]).code, Code::InvalidArgument);
}

#[test]
fn limits_fail_as_resource_exhausted() {
    let mut parser = Parser::new(Limits { xml_bytes: 120, ..LIMITS });
    parser.push(OPEN).unwrap();
    assert_eq!(parser.push(&"x".repeat(100)).unwrap_err().code, Code::ResourceExhausted);

    let mut parser = Parser::new(Limits { incomplete_markup_bytes: 8, ..LIMITS });
    parser.push(OPEN).unwrap();
    assert_eq!(parser.push("<voice name=\"long").unwrap_err().code, Code::ResourceExhausted);
}

#[test]
fn separators_keep_sentences_apart_without_source_bytes() {
    let items = Parser::new(LIMITS).push(&document("<s>One.</s><s>Two.</s>")).unwrap();

    assert_eq!(texts(&items), "One. Two. ");
    assert_eq!(items[2], Item::Text(Decoded { text: " ".into(), spans: Vec::new() }));
}
