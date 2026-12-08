use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::output::Writer;
use super::pb;
use super::pb::output_event::Event;
use super::setup::{Container, Setup, Timing};
use super::sources::Book;
use super::ssml::{Decoded, Span};
use crate::markup::Resolution;
use crate::{Alignment, AlignmentItem, AlignmentType, AudioChunk, ModelInfo, StreamEvent};

fn writer(kind: &'static str, alignment: AlignmentType) -> (Writer, Arc<Mutex<Book>>) {
    let info = ModelInfo {
        model_id: "stub".into(),
        supported_languages: vec!["en-us".into()],
        default_language: "en-us".into(),
        sample_rate: 24_000,
        features: Vec::new(),
        styles: Vec::new(),
        actions: Vec::new(),
    };
    let voices = vec!["default".to_owned()];
    let setup = Setup {
        model: "stub".into(),
        resolution: Resolution::new(&info, &voices),
        info,
        voices,
        speakers: HashMap::new(),
        default_voice: "default".into(),
        timing: Some(Timing { alignment, kind, provenance: "native" }),
        breaks: false,
        container: Container::Raw,
        manual_flush: false,
        effective: pb::Config::default(),
    };
    let book = Arc::new(Mutex::new(Book::default()));
    book.lock().unwrap().append(&Decoded { text: "hello world".into(), spans: vec![Span { text: 0..11, source: 100..111, exact: true }] });
    (Writer::new(Arc::new(setup), book.clone()).unwrap(), book)
}

fn chunk(start_us: u64, items: Vec<(&str, std::ops::Range<usize>, u64, u64)>) -> StreamEvent {
    StreamEvent::Audio(AudioChunk {
        audio: vec![0.0; 240],
        sample_rate: 24_000,
        chunk_index: 0,
        source: 0..11,
        start_us,
        alignment: Some(Alignment {
            kind: AlignmentType::Word,
            items: items
                .into_iter()
                .map(|(item, span, start_ms, end_ms)| AlignmentItem { item: item.into(), span, start_ms, end_ms })
                .collect(),
        }),
    })
}

fn annotations(writer: &mut Writer, events: Vec<StreamEvent>) -> Vec<pb::Annotation> {
    let mut output = Vec::new();
    for event in events {
        writer.event(event, &mut output).unwrap();
    }
    writer.event(StreamEvent::End { finished: true }, &mut output).unwrap();
    output.into_iter().filter_map(|event| if let Event::Annotations(batch) = event { Some(batch.items) } else { None }).flatten().collect()
}

#[test]
fn words_cut_at_a_window_boundary_are_reported_once() {
    for gap_us in [0, 1_000] {
        let (mut writer, _) = writer("word", AlignmentType::Word);
        let words = annotations(
            &mut writer,
            vec![
                chunk(0, vec![("hello", 0..5, 0, 900), ("world", 6..11, 900, 1_000)]),
                chunk(1_000_000 + gap_us, vec![("world", 6..11, 0, 100)]),
            ],
        );

        let spans = words.iter().map(|word| (word.value.as_str(), word.start_us.unwrap(), word.end_us.unwrap())).collect::<Vec<_>>();
        assert_eq!(spans, [("hello", 0, 900_000), ("world", 900_000, 1_100_000 + gap_us)]);
        assert_eq!((words[1].sources[0].start_utf8, words[1].sources[0].end_utf8), (106, 111));
    }
}

#[test]
fn repeated_phonemes_of_a_word_stay_separate_unless_they_meet() {
    let (mut writer, _) = writer("phoneme", AlignmentType::Phoneme);
    let phonemes =
        annotations(&mut writer, vec![chunk(0, vec![("l", 0..5, 0, 50), ("l", 0..5, 50, 100)]), chunk(500_000, vec![("l", 0..5, 0, 50)])]);

    assert_eq!(phonemes.len(), 3);
}
