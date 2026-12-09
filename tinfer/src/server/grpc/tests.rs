use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

use super::elements::elements;
use super::output::Writer;
use super::pb;
use super::pb::output_event::Event;
use super::setup::{Setup, Timing};
use super::sources::Book;
use super::ssml::{Decoded, Span};
use crate::markup::{Feature, Resolution};
use crate::{Alignment, AlignmentItem, AlignmentType, AudioChunk, ModelInfo, StreamEvent};

/// A setup for a model that renders `features` itself and lists `styles`.
fn setup(features: Vec<Feature>, styles: &[&str], timing: Option<Timing>) -> Setup {
    let info = ModelInfo {
        model_id: "stub".into(),
        supported_languages: vec!["en-us".into(), "pl".into()],
        default_language: "en-us".into(),
        sample_rate: 24_000,
        features,
        styles: styles.iter().map(|style| (*style).to_owned()).collect(),
        actions: Vec::new(),
    };
    let voices = vec!["default".to_owned()];
    Setup {
        model: "stub".into(),
        resolution: Resolution::new(&info, &voices),
        info,
        voices,
        speakers: HashMap::new(),
        default_voice: "default".into(),
        timing,
        breaks: false,
        format: "pcm_24000".parse().unwrap(),
        manual_flush: false,
        settings: serde_json::Map::new(),
        effective: pb::Config::default(),
    }
}

#[test]
fn the_manifest_lists_each_rendered_element_with_the_attributes_that_render() {
    let listed = elements(&setup(vec![Feature::Style, Feature::Rate], &["whispering"], None));
    let named = |name: &str| listed.iter().find(|element| element["element"] == name).unwrap_or(&Value::Null);
    assert_eq!(named("style")["attributes"]["name"], json!({"enum": ["whispering"]}));
    assert_eq!(named("style")["required_attributes"], json!(["name"]));
    // The model renders rate and the engine volume; nothing renders pitch or a duration.
    let prosody = named("prosody")["attributes"].as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>();
    assert_eq!(prosody, ["rate", "volume", "xml:id"]);
    assert_eq!(named("prosody")["attributes"]["rate"]["feature"], "ssml.prosody.rate");
    assert_eq!(named("prosody")["any_of_attributes"], json!(["rate", "volume"]));
    assert_eq!(named("speak")["attributes"]["xml:lang"]["pattern"], "^([eE][nN]-[uU][sS]|[pP][lL](-[A-Za-z0-9]{1,8})*)$");
    assert!(named("emphasis").is_null() && named("do").is_null());
}

fn writer(kind: &'static str, alignment: AlignmentType) -> (Writer, Arc<Mutex<Book>>) {
    let setup = setup(Vec::new(), &[], Some(Timing { alignment, kind, provenance: "native" }));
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

#[test]
fn a_config_sets_model_settings_by_its_seed_and_its_extension() {
    let number = |number: f64| prost_types::Value { kind: Some(prost_types::value::Kind::NumberValue(number)) };
    let object = |fields: Vec<(&str, prost_types::Value)>| prost_types::Struct { fields: fields.into_iter().map(|(name, value)| (name.to_owned(), value)).collect() };
    let nested = |fields| prost_types::Value { kind: Some(prost_types::value::Kind::StructValue(object(fields))) };
    let model = nested(vec![("top_k", number(20.0)), ("temperature", number(0.6))]);
    let config = pb::Config { seed: Some(7), extensions: Some(object(vec![(super::setup::MODEL_SETTINGS, model.clone())])), ..pb::Config::default() };
    assert_eq!(serde_json::Value::Object(super::setup::settings(&config).unwrap()), serde_json::json!({"seed": 7, "top_k": 20, "temperature": 0.6}));
    let other = pb::Config { extensions: Some(object(vec![("other.v1", model)])), ..pb::Config::default() };
    assert_eq!(super::setup::settings(&other).unwrap_err().code(), tonic::Code::Unimplemented);
    let empty = pb::Config { extensions: Some(object(vec![(super::setup::MODEL_SETTINGS, nested(vec![("top_k", prost_types::Value::default())]))])), ..pb::Config::default() };
    assert_eq!(super::setup::settings(&empty).unwrap_err().code(), tonic::Code::InvalidArgument);
}
