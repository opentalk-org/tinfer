use std::fs;
use std::path::PathBuf;

use tinfer::{Engine, Error, ModelConfig};

use crate::common;

/// The stub with `max_tokens` characters per unit, from a manifest of its own.
fn stub_with_max_tokens(max_tokens: usize) -> ModelConfig {
    let model = common::stub_model();
    let path = std::env::temp_dir().join(format!("tinfer-stub-{max_tokens}-{}", std::process::id()));
    fs::create_dir_all(&path).unwrap();
    let manifest = fs::read_to_string(model.path.join("manifest.toml")).unwrap();
    fs::write(path.join("manifest.toml"), manifest.replace("max_tokens = 100000", &format!("max_tokens = {max_tokens}"))).unwrap();
    ModelConfig { path: PathBuf::from(path), ..model }
}

#[test]
fn a_stream_past_the_limit_is_refused_as_busy_until_one_closes() {
    let engine = Engine::new(common::config(vec![ModelConfig { max_streams: 2, ..common::stub_model() }])).unwrap();
    let first = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    let second = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    let refused = engine.create_stream("stub", "default", engine.stream_params()).err().expect("the third stream is over the limit");
    assert!(matches!(refused, Error::Busy(_)), "{refused:?}");

    second.add_text("still served ").unwrap();
    second.force_generate().unwrap();
    assert!(!second.collect_audio().unwrap().is_empty(), "streams within the limit keep working");
    first.close().unwrap();
    let third = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    third.close().unwrap();
    second.close().unwrap();
    engine.stop().unwrap();
}

#[test]
fn a_stream_dropped_without_a_close_gives_its_place_back() {
    let engine = Engine::new(common::config(vec![ModelConfig { max_streams: 1, ..common::stub_model() }])).unwrap();
    let abandoned = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    abandoned.add_text("never read ").unwrap();
    drop(abandoned);
    let next = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    next.close().unwrap();
    engine.stop().unwrap();
}

#[test]
fn text_longer_than_the_model_takes_is_cut_into_units_that_cover_it_in_order() {
    let engine = Engine::new(common::config(vec![stub_with_max_tokens(12)])).unwrap();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    let text = "A sentence, then another one. And a 1234567890123456789 number";
    stream.add_text(text).unwrap();
    stream.force_generate().unwrap();
    let chunks = stream.collect_audio().unwrap();
    stream.close().unwrap();
    engine.stop().unwrap();

    assert!(chunks.len() >= text.len().div_ceil(12), "one unit per model-sized piece");
    assert_eq!(chunks[0].source.start, 0);
    assert_eq!(chunks.last().unwrap().source.end, text.len());
    assert!(chunks.windows(2).all(|pair| pair[0].source.end == pair[1].source.start), "units follow each other without gaps");
    let pieces = chunks.iter().map(|chunk| &text[chunk.source.clone()]).collect::<Vec<_>>();
    assert!(pieces.contains(&"then "), "cuts fall at breaks where one is in reach: {pieces:?}");
    // The stub renders 40 to 42 samples per character of a unit.
    let samples = chunks.iter().map(|chunk| chunk.audio.len()).sum::<usize>();
    assert!((40 * text.len()..=42 * text.len()).contains(&samples), "every character is rendered once");
}
