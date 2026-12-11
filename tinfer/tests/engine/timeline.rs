use std::time::Duration;

use tinfer::markup::{Event, Input};
use tinfer::{AlignmentType, AudioChunk, Engine, Stream, StreamEvent, StreamParams};

use crate::common;

fn engine() -> Engine {
    Engine::new(common::config(vec![common::stub_model()])).unwrap()
}

fn incremental_engine() -> Engine {
    let mut model = common::stub_model();
    model.model = "stub-incremental".into();
    Engine::new(common::config(vec![model])).unwrap()
}

/// Reads events through the end of the stream.
fn events(stream: &Stream) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    loop {
        let event = stream.recv_event().unwrap();
        let finished = event == StreamEvent::End { finished: true };
        events.push(event);
        if finished {
            return events;
        }
    }
}

fn audio(event: &StreamEvent) -> &AudioChunk {
    match event {
        StreamEvent::Audio(chunk) => chunk,
        other => panic!("expected audio, got {other:?}"),
    }
}

fn micros(samples: usize) -> u64 {
    samples as u64 * 1_000_000 / 24_000
}

#[test]
fn breaks_insert_silence_on_the_utterance_clock() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("ab").unwrap();
    stream.push(vec![Input::Event(Event::Break { time: Some(Duration::from_millis(250)) })]).unwrap();
    stream.add_text("cd").unwrap();
    stream.finish().unwrap();

    let events = events(&stream);
    assert_eq!(events.len(), 5);
    let (first, silence, second) = (audio(&events[0]), audio(&events[2]), audio(&events[3]));
    assert_eq!(events[1], StreamEvent::Break { at_us: micros(first.audio.len()), duration: Duration::from_millis(250) });
    assert_eq!((first.source.clone(), silence.source.clone(), second.source.clone()), (0..2, 2..2, 2..4));
    assert_eq!(silence.audio, vec![0.0; 6_000]);
    assert_eq!(silence.start_us, micros(first.audio.len()));
    assert_eq!(second.start_us, micros(first.audio.len() + 6_000));
    engine.stop().unwrap();
}

#[test]
fn breaks_waiting_behind_a_text_are_limited() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("ab").unwrap();
    let breaks = |count: usize| vec![Input::Event(Event::Break { time: Some(Duration::from_secs(30)) }); count];
    stream.push(breaks(10)).unwrap();
    let refused = stream.push(breaks(1)).unwrap_err();
    assert!(matches!(&refused, tinfer::Error::Validation(reason) if reason.contains("300s")), "{refused:?}");
    stream.close().unwrap();
    engine.stop().unwrap();
}

#[test]
fn marks_report_the_clock_after_the_audio_before_them() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("hello").unwrap();
    stream.push(vec![Input::Event(Event::Mark("middle".into()))]).unwrap();
    stream.add_text("world").unwrap();
    stream.finish().unwrap();

    let events = events(&stream);
    let first = audio(&events[0]);
    assert_eq!(first.source, 0..5);
    assert_eq!(events[1], StreamEvent::Mark { name: "middle".into(), at_us: micros(first.audio.len()) });
    assert_eq!(audio(&events[2]).source, 5..10);
    assert_eq!(events.len(), 4);
    engine.stop().unwrap();
}

#[test]
fn flush_is_acknowledged_after_earlier_audio_and_before_later_audio() {
    let engine = incremental_engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("one").unwrap();
    stream.flush(7).unwrap();
    stream.add_text("two").unwrap();
    stream.finish().unwrap();

    let events = events(&stream);
    let sources = events.iter().filter_map(|event| matches!(event, StreamEvent::Audio(_)).then(|| audio(event).source.clone()));
    let flushed = events.iter().position(|event| *event == StreamEvent::Flushed(7)).unwrap();
    assert!(flushed > 0);
    assert!(events[..flushed].iter().all(|event| audio(event).source.end <= 3));
    assert!(events[flushed + 1..events.len() - 1].iter().all(|event| audio(event).source.start >= 3));
    assert_eq!(sources.last(), Some(3..6));
    engine.stop().unwrap();
}

#[test]
fn source_ranges_and_alignment_index_the_original_utf8_input() {
    let text = "Zażółć gęślą jaźń, a potem pchnij w tę łódź jeża lub ośm skrzyń fig i idź dalej bez zatrzymywania się aż do samego domu. Pchnąć w tę łódź jeża.";
    let engine = Engine::new(common::config(vec![common::stub_model()])).unwrap();
    let params = StreamParams { alignment_type: AlignmentType::Char, ..engine.stream_params() };
    let stream = engine.create_stream("stub", "default", params).unwrap();
    stream.add_text(text).unwrap();
    stream.finish().unwrap();

    let chunks = stream.collect_audio().unwrap();
    assert!(chunks.len() > 1);
    assert_eq!(chunks.first().unwrap().source.start, 0);
    assert_eq!(chunks.last().unwrap().source.end, text.len());
    for pair in chunks.windows(2) {
        assert_eq!(pair[0].source.end, pair[1].source.start);
    }
    for item in chunks.iter().flat_map(|chunk| &chunk.alignment.as_ref().unwrap().items) {
        assert_eq!(&text[item.span.clone()], item.item);
    }
    engine.stop().unwrap();
}

#[test]
fn read_ahead_models_render_their_last_unit_once_a_pause_ends_a_sentence() {
    let engine = incremental_engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("Hello world.").unwrap();
    std::thread::sleep(Duration::from_millis(20));
    assert!(stream.get_audio().unwrap().is_empty());

    let chunks = stream.collect_audio().unwrap();
    assert_eq!(chunks.iter().map(|chunk| chunk.source.clone()).collect::<Vec<_>>(), vec![0..6, 6..12]);
    engine.stop().unwrap();
}

#[test]
fn incremental_models_receive_text_while_earlier_units_render() {
    let mut model = common::stub_model();
    model.model = "stub-incremental".into();
    let engine = Engine::new(common::config(vec![model])).unwrap();
    let params = StreamParams { model: serde_json::json!({"characters_per_call": 1}), ..engine.stream_params() };
    let stream = engine.create_stream("stub", "default", params).unwrap();
    stream.add_text("abc").unwrap();
    stream.force_generate().unwrap();
    assert_eq!(stream.recv().unwrap().unwrap().source, 0..3);
    stream.add_text("de").unwrap();
    stream.finish().unwrap();

    let spans = stream.collect_audio().unwrap().into_iter().map(|chunk| chunk.source).collect::<Vec<_>>();
    assert_eq!(spans, vec![0..3, 0..3, 3..5, 3..5]);
    stream.close().unwrap();
    engine.stop().unwrap();
}

#[test]
fn incremental_models_receive_whole_words_as_they_arrive() {
    let engine = incremental_engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("Dr. Smith went home. Another sen").unwrap();
    // The words there are reach the model; the word still arriving waits for its end.
    std::thread::sleep(Duration::from_millis(30));
    stream.add_text("tence follows.").unwrap();
    stream.force_generate().unwrap();

    let spans = stream.collect_audio().unwrap().into_iter().map(|chunk| chunk.source).collect::<Vec<_>>();
    assert_eq!((spans[0].clone(), spans[spans.len() - 1].end), (0..29, 46));
    engine.stop().unwrap();
}
