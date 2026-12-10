use std::time::Duration;

use tinfer::markup::{Control, Event, Input, Language, Prosody, Setting, Source, Volume};
use tinfer::{AlignmentType, Engine, Error, Stream, StreamEvent, StreamParams};

use crate::common;

fn engine() -> Engine {
    Engine::new(common::config(vec![common::stub_model()])).unwrap()
}

fn stream(engine: &Engine) -> Stream {
    engine.create_stream("stub", "default", engine.stream_params()).unwrap()
}

fn text(text: &str) -> Input {
    Input::Text(text.into())
}

#[test]
fn scope_controls_apply_until_closed() {
    let engine = engine();
    let stream = stream(&engine);
    stream
        .push(vec![
            text("ab"),
            Input::Open(Control::Voice(Source::Name("quiet".into()))),
            Input::Open(Control::Language(Language::Tag("pl-PL".into()))),
            text("ab"),
            Input::Close,
            Input::Close,
            text("ab"),
        ])
        .unwrap();
    stream.finish().unwrap();

    let chunks = stream.collect_audio().unwrap();
    let sources = chunks.iter().map(|chunk| chunk.source.clone()).collect::<Vec<_>>();
    assert_eq!(sources, [0..2, 2..4, 4..6]);
    let halved = chunks[0].audio.iter().map(|sample| sample * 0.5).collect::<Vec<_>>();
    assert_eq!(chunks[1].audio, halved);
    assert_eq!(chunks[2].audio, chunks[0].audio);
    engine.stop().unwrap();
}

#[test]
fn a_batch_with_an_unrenderable_input_is_rejected_whole() {
    let engine = engine();
    let stream = stream(&engine);
    let unsupported = |inputs: Vec<Input>| stream.push(inputs).unwrap_err();

    let error = unsupported(vec![text("ab"), Input::Open(Control::Emphasis(0.9)), text("cd"), Input::Close]);
    assert!(matches!(&error, Error::Unsupported { input: 1, message } if message.starts_with("ssml.emphasis")), "{error:?}");
    let error = unsupported(vec![Input::Open(Control::Language(Language::Tag("de".into()))), Input::Close]);
    assert!(matches!(error, Error::Unsupported { input: 0, .. }), "{error:?}");
    let error = unsupported(vec![Input::Open(Control::Language(Language::Detect)), Input::Close]);
    assert!(matches!(&error, Error::Unsupported { message, .. } if message.starts_with("ssml.lang.und")), "{error:?}");
    let rate = Prosody { rate: Some(Setting::Relative(1.3)), pitch: None, volume: None, duration: None };
    let error = unsupported(vec![Input::Open(Control::Prosody(rate)), text("cd"), Input::Close]);
    assert!(matches!(&error, Error::Unsupported { input: 0, message } if message.starts_with("ssml.prosody.rate")), "{error:?}");
    let long = Input::Event(Event::Break { time: Some(Duration::from_millis(30_001)) });
    assert!(matches!(&unsupported(vec![long]), Error::Unsupported { message, .. } if message.starts_with("ssml.break")));
    let long = Input::Event(Event::Pause { min: Duration::ZERO, max: Duration::from_secs(31) });
    assert!(matches!(&unsupported(vec![long]), Error::Unsupported { message, .. } if message.starts_with("ssml.break")));
    assert!(matches!(unsupported(vec![Input::Open(Control::Voice(Source::Name("missing".into())))]), Error::Catalog(_)));
    let described = Input::Open(Control::Voice(Source::Prompt("an old man".into())));
    assert!(matches!(&unsupported(vec![described]), Error::Unsupported { message, .. } if message.starts_with("tts.turn")));
    assert!(matches!(unsupported(vec![Input::Close]), Error::Validation(_)));

    let limit = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    limit.push(vec![Input::Event(Event::Break { time: Some(Duration::from_secs(30)) })]).unwrap();
    limit.cancel().unwrap();
    stream.push(vec![text("ok")]).unwrap();
    stream.finish().unwrap();
    let sources = stream.collect_audio().unwrap().into_iter().map(|chunk| chunk.source).collect::<Vec<_>>();
    assert_eq!(sources, [0..2]);
    engine.stop().unwrap();
}

#[test]
fn substitutions_render_the_alias_and_report_the_replaced_input() {
    let engine = engine();
    let params = StreamParams { alignment_type: AlignmentType::Char, ..engine.stream_params() };
    let stream = engine.create_stream("stub", "default", params).unwrap();
    stream
        .push(vec![
            text("Pay "),
            Input::Open(Control::Substitute("one dollar".into())),
            text("$1"),
            Input::Close,
            Input::Event(Event::Mark("after".into())),
            Input::Open(Control::Substitute(String::new())),
            text("[silent]"),
            Input::Close,
            text(" now"),
        ])
        .unwrap();
    stream.finish().unwrap();

    let mut chunks = Vec::new();
    let mut mark = None;
    loop {
        match stream.recv_event().unwrap() {
            StreamEvent::Audio(chunk) => chunks.push(chunk),
            StreamEvent::Mark { name, at_us } => mark = Some((name, at_us, chunks.len())),
            StreamEvent::End { finished: true } => break,
            event => panic!("unexpected {event:?}"),
        }
    }
    assert_eq!(chunks[0].source, 0..6);
    let items = &chunks[0].alignment.as_ref().unwrap().items;
    let spoken = items.iter().map(|item| item.item.as_str()).collect::<String>();
    assert_eq!(spoken, "Pay one dollar");
    assert!(items.iter().filter(|item| item.item == "o" || item.item == "d").all(|item| item.span == (4..6)));
    assert_eq!(mark, Some(("after".into(), chunks[0].start_us + chunks[0].audio.len() as u64 * 1_000_000 / 24_000, 1)));
    assert_eq!(chunks[1].source, 14..18);
    engine.stop().unwrap();
}

#[test]
fn pauses_render_a_length_within_their_range() {
    let engine = engine();
    let stream = stream(&engine);
    let pause = Event::Pause { min: Duration::from_millis(100), max: Duration::from_millis(300) };
    stream.push(vec![text("ab"), Input::Event(pause), text("cd")]).unwrap();
    stream.finish().unwrap();

    let mut breaks = Vec::new();
    while let event = stream.recv_event().unwrap()
        && event != (StreamEvent::End { finished: true })
    {
        if let StreamEvent::Break { duration, .. } = event {
            breaks.push(duration);
        }
    }
    assert!(matches!(breaks[..], [length] if (Duration::from_millis(100)..=Duration::from_millis(300)).contains(&length)), "{breaks:?}");
    engine.stop().unwrap();
}

#[test]
fn malformed_inputs_are_rejected_and_the_engine_keeps_serving() {
    let engine = engine();
    let stream = stream(&engine);
    let empty = Prosody { rate: None, pitch: None, volume: None, duration: None };
    let inverted = Event::Pause { min: Duration::from_millis(300), max: Duration::from_millis(100) };
    for inputs in [vec![Input::Open(Control::Prosody(empty)), Input::Close], vec![Input::Event(inverted)]] {
        assert!(matches!(stream.push(inputs), Err(Error::Validation(_))));
    }

    let fresh = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    fresh.push(vec![text("ok")]).unwrap();
    fresh.finish().unwrap();
    assert_eq!(fresh.collect_audio().unwrap().len(), 1);
    engine.stop().unwrap();
}

fn volume(volume: Volume) -> Input {
    Input::Open(Control::Prosody(Prosody { rate: None, pitch: None, volume: Some(volume), duration: None }))
}

#[test]
fn volume_scales_the_audio_and_silent_keeps_its_timing() {
    let engine = engine();
    let stream = stream(&engine);
    let half = -20.0 * 2f64.log10();
    stream
        .push(vec![text("ab"), volume(Volume::Decibels(half)), text("ab"), Input::Close, volume(Volume::Silent), text("ab"), Input::Close])
        .unwrap();
    stream.finish().unwrap();

    let chunks = stream.collect_audio().unwrap();
    assert_eq!(chunks.len(), 3);
    assert!(chunks[1].audio.iter().zip(&chunks[0].audio).all(|(scaled, full)| (scaled - full * 0.5).abs() < 1e-6));
    assert_eq!(chunks[2].audio.len(), chunks[0].audio.len());
    assert!(chunks[2].audio.iter().all(|sample| *sample == 0.0));
    engine.stop().unwrap();
}

#[test]
fn a_break_without_a_time_renders_the_pause_between_sentences() {
    let engine = engine();
    let stream = stream(&engine);
    stream.push(vec![text("ab"), Input::Event(Event::Break { time: None }), text("cd")]).unwrap();
    stream.finish().unwrap();

    let mut sources = Vec::new();
    let mut breaks = Vec::new();
    loop {
        match stream.recv_event().unwrap() {
            StreamEvent::Audio(chunk) if !chunk.source.is_empty() => sources.push(chunk.source),
            StreamEvent::Audio(_) => {}
            StreamEvent::Break { duration, .. } => breaks.push(duration),
            StreamEvent::End { finished: true } => break,
            event => panic!("unexpected {event:?}"),
        }
    }
    assert_eq!(sources, [0..2, 2..4]);
    assert_eq!(breaks, [Duration::from_millis(700)]);
    engine.stop().unwrap();
}
