use std::time::Duration;

use super::super::{Code, Decoded, Item, Limits, Parser, Scope, Span};
use super::{LIMITS, OPEN, assert_split_invariant, document, error, parse, texts};
use crate::markup::{Control, Event, Language};

#[test]
fn text_maps_to_its_original_bytes() {
    let source = document("Zażółć &amp; jaźń");
    let items = parse(&[&source]).unwrap();
    let start = OPEN.len();

    assert_eq!(items[0], Item::Open { scope: Scope::Speak { language: Some(Language::Tag("en-US".into())) }, source: 0..start });
    let Item::Text(decoded) = &items[1] else { panic!("expected text") };
    assert_eq!(decoded.text, "Zażółć & jaźń");
    assert_eq!(decoded.spans[1], Span { text: 11..12, source: start + 11..start + 16, exact: false });
    assert_eq!(&source[decoded.spans[2].source.clone()], " jaźń");
}

#[test]
fn every_split_point_parses_like_the_whole_document() {
    let source = document(
        "<!-- note -->\r\nDzień &#x105; dobry. Again <voice name=\"alice\">Hi <lang xml:lang=\"pl\">cześć</lang> \
         <break time=\"250ms\"/><mark name=\"m1\"/>there <sub alias=\"one dollar\">$1</sub></voice>",
    );
    let whole = assert_split_invariant(&source);

    assert_eq!(texts(&whole), "\nDzień ą dobry. Again Hi cześć there $1");
    let events = whole.iter().filter_map(|item| if let Item::Event { event, source } = item { Some((event, source)) } else { None });
    let (break_event, mark) = {
        let events = events.collect::<Vec<_>>();
        (events[0].clone(), events[1].clone())
    };
    assert_eq!(break_event.0, &Event::Break { time: Some(Duration::from_millis(250)), strength: None });
    assert_eq!(&source[break_event.1.clone()], "<break time=\"250ms\"/>");
    assert_eq!((mark.0, &source[mark.1.clone()]), (&Event::Mark("m1".into()), "<mark name=\"m1\"/>"));
}

#[test]
fn atomic_content_is_released_when_its_element_closes() {
    let mut parser = Parser::new(LIMITS);
    let opened = parser.push(&format!("{OPEN}Pay <sub alias=\"one dollar\">1 U")).unwrap();
    assert!(matches!(opened.last(), Some(Item::Open { scope: Scope::Control(Control::Substitute(_)), .. })));
    assert_eq!(parser.check_flush().unwrap_err().code, Code::FailedPrecondition);

    let closed = parser.push("SD</sub> now").unwrap();
    assert_eq!(texts(&closed), "1 USD now");
    assert!(matches!(closed[2], Item::Close { .. }));
    parser.check_flush().unwrap();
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
    parser.check_flush().unwrap();
    parser.push("<prosody duration=\"2s\">Timed <emphasis>").unwrap();
    assert_eq!(parser.check_flush().unwrap_err().code, Code::FailedPrecondition);
    parser.push("text</emphasis></prosody>").unwrap();
    parser.check_flush().unwrap();
}

#[test]
fn malformed_documents_are_invalid() {
    let cases = [
        document("<blink>x</blink>"),
        document("<break time=\"1s\">x</break>"),
        document("<mark name=\"a\"/><mark name=\"a\"/>"),
        document("<p>x</p>"),
        document("<s>x</s>"),
        document("<voice>x</voice>"),
        document("&nbsp;"),
        document("x</voice>"),
        format!("{}<speak/>", document("x")),
        format!("{} trailing", document("x")),
        "<speak xmlns=\"http://www.w3.org/2001/10/synthesis\">x</speak>".into(),
        "<speak version=\"1.1\">x</speak>".into(),
        document("<tts:style name=\"x\">x</tts:style>"),
        format!("<!DOCTYPE speak>{}", document("x")),
    ];
    for case in cases {
        assert_eq!(error(&[&case]).code, Code::InvalidArgument, "{case}");
    }
    assert_eq!(error(&[OPEN, "unclosed"]).code, Code::InvalidArgument);
}

#[test]
fn the_root_needs_no_attributes() {
    let items = parse(&["<speak>x</speak>"]).unwrap();
    assert!(matches!(items[0], Item::Open { scope: Scope::Speak { language: None }, .. }));
}

#[test]
fn an_element_without_content_needs_no_slash() {
    let slashed = parse(&[&document("a<break time=\"1s\"/>b<mark name=\"m\"/>")]).unwrap();
    let bare = parse(&[&document("a<break time=\"1s\">b<mark name=\"m\">")]).unwrap();
    let events = |items: &[Item]| items.iter().filter_map(|item| if let Item::Event { event, .. } = item { Some(event.clone()) } else { None }).collect::<Vec<_>>();
    assert_eq!(events(&bare), events(&slashed));
    assert_eq!(events(&bare).len(), 2);
}

#[test]
fn limits_fail_as_resource_exhausted() {
    let mut parser = Parser::new(Limits { xml_bytes: 100, ..LIMITS });
    parser.push(OPEN).unwrap();
    assert_eq!(parser.push(&"x".repeat(100)).unwrap_err().code, Code::ResourceExhausted);

    let mut parser = Parser::new(Limits { incomplete_markup_bytes: 8, ..LIMITS });
    parser.push(OPEN).unwrap();
    assert_eq!(parser.push("<voice name=\"long").unwrap_err().code, Code::ResourceExhausted);
}

#[test]
fn separators_keep_blocks_apart_without_source_bytes() {
    let items = Parser::new(LIMITS).push(&document("<turn speaker=\"a\">One.</turn><turn speaker=\"b\">Two.</turn>Three.")).unwrap();

    assert_eq!(texts(&items), "One. Two. Three.");
    assert!(items.contains(&Item::Text(Decoded { text: " ".into(), spans: Vec::new() })));
}
