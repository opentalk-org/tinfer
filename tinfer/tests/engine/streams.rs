use std::sync::mpsc;
use std::time::Duration;

use tinfer::{AudioChunk, Engine, StreamParams};

use crate::common;

fn engine() -> Engine {
    Engine::new(common::config(vec![common::stub_model()])).unwrap()
}

#[test]
fn normal_engine_matches_tinfer_stream_flow() {
    let engine = engine();

    assert_eq!(engine.get_model_ids().unwrap(), vec!["stub"]);
    assert_eq!(engine.get_voice_ids("stub").unwrap(), vec!["default", "quiet"]);

    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("hello ").unwrap();
    stream.force_generate().unwrap();
    let chunks = stream.collect_audio().unwrap();

    assert_eq!(chunks.len(), 1);
    assert!(!chunks[0].audio.is_empty());
    assert_eq!(chunks[0].source, 0..6);
    assert_eq!(chunks[0].chunk_index, 0);
    stream.close().unwrap();
    engine.unload_model("stub", Duration::ZERO).unwrap();
    assert!(engine.get_model_ids().unwrap().is_empty());
    engine.stop().unwrap();
}

#[test]
fn stream_can_generate_more_than_once() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();

    stream.add_text("first ").unwrap();
    stream.force_generate().unwrap();
    assert_eq!(stream.collect_audio().unwrap()[0].source, 0..6);

    stream.add_text("second").unwrap();
    stream.force_generate().unwrap();
    assert_eq!(stream.collect_audio().unwrap()[0].source, 6..12);

    stream.close().unwrap();
    engine.stop().unwrap();
}

#[test]
fn model_continuations_yield_audio_without_blocking_the_stream() {
    let engine = engine();
    let stream = engine
        .create_stream("stub", "default", StreamParams { model: serde_json::json!({"characters_per_call": 2}), ..engine.stream_params() })
        .unwrap();

    stream.add_text("first").unwrap();
    stream.force_generate().unwrap();
    let chunks = stream.collect_audio().unwrap();

    assert_eq!(chunks.iter().map(|chunk| chunk.audio.len()).collect::<Vec<_>>(), vec![81, 81, 40]);
    assert_eq!(chunks.iter().map(|chunk| chunk.chunk_index).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert!(chunks.iter().all(|chunk| chunk.source == (0..5)));

    stream.add_text("more").unwrap();
    stream.force_generate().unwrap();
    let chunks = stream.collect_audio().unwrap();
    assert_eq!(chunks.iter().map(|chunk| chunk.audio.len()).collect::<Vec<_>>(), vec![81, 81]);
    assert_eq!(chunks.iter().map(|chunk| chunk.chunk_index).collect::<Vec<_>>(), vec![3, 4]);
    assert!(chunks.iter().all(|chunk| chunk.source == (5..9)));
    stream.close().unwrap();
    engine.stop().unwrap();
}

#[test]
fn a_new_stream_joins_between_acoustic_continuations() {
    let engine = engine();
    let params = StreamParams {
        model: serde_json::json!({"characters_per_call": 1}),
        ..engine.stream_params()
    };
    let long = engine.create_stream("stub", "default", params.clone()).unwrap();
    long.add_text(&"a".repeat(10_000)).unwrap();
    long.force_generate().unwrap();
    assert!(long.recv().unwrap().is_some());

    let short = engine.create_stream("stub", "default", params).unwrap();
    short.add_text("xy").unwrap();
    short.force_generate().unwrap();
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || tx.send(short.recv()).unwrap());

    let mut long_chunks = 0;
    let first_short = loop {
        match rx.try_recv() {
            Ok(result) => break result.unwrap(),
            Err(mpsc::TryRecvError::Empty) => {
                if long.recv().unwrap().is_none() {
                    break rx.recv_timeout(Duration::from_secs(1)).expect("short stream must join active generation").unwrap();
                }
                long_chunks += 1;
            }
            Err(mpsc::TryRecvError::Disconnected) => panic!("short stream worker disconnected"),
        }
    };
    assert!(first_short.is_some());
    assert!(long_chunks < 9_999, "long stream completed before the short stream joined");
    long.close().unwrap();
    engine.stop().unwrap();
}

#[test]
fn an_unread_stream_does_not_block_another_stream() {
    let engine = engine();
    let params = StreamParams { model: serde_json::json!({"characters_per_call": 1}), ..engine.stream_params() };
    let unread = engine.create_stream("stub", "default", params).unwrap();
    unread.add_text("abcdefghijkl").unwrap();
    unread.force_generate().unwrap();
    std::thread::sleep(Duration::from_millis(20));

    let worker_engine = engine.clone();
    let (tx, rx) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        let stream = worker_engine.start_stream("stub", "default", "other", worker_engine.stream_params()).unwrap();
        let chunks = stream.collect_audio().unwrap();
        stream.close().unwrap();
        tx.send(chunks).unwrap();
    });
    let chunks = rx.recv_timeout(Duration::from_secs(2)).expect("unread audio must not block the coordinator");
    assert!(!chunks[0].audio.is_empty());
    worker.join().unwrap();
    unread.close().unwrap();
    engine.stop().unwrap();
}

#[test]
fn cancellation_is_delivered_to_the_stream() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("cancel me").unwrap();
    stream.cancel().unwrap();
    assert!(stream.recv().is_err());
    engine.stop().unwrap();
}

#[test]
fn full_generation_merges_chunks() {
    let engine = engine();
    let chunk: AudioChunk = engine.generate_full("stub", "default", "hello", engine.stream_params()).unwrap();
    assert!(!chunk.audio.is_empty());
    assert_eq!(chunk.source, 0..5);
    engine.stop().unwrap();
}

#[test]
fn a_pause_renders_finished_sentences_and_keeps_an_unfinished_one() {
    let mut config = common::config(vec![common::stub_model()]);
    config.defaults.inactivity_timeout_ms = 5;
    let engine = Engine::new(config).unwrap();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("Short one. And an unfin").unwrap();
    assert_eq!(stream.recv().unwrap().unwrap().source, 0..11);
    std::thread::sleep(Duration::from_millis(30));
    assert!(stream.get_audio().unwrap().is_empty());
    stream.add_text("ished one.").unwrap();
    assert_eq!(stream.collect_audio().unwrap().last().unwrap().source.end, 33);
    engine.stop().unwrap();
}

#[test]
fn forced_long_text_uses_language_sentence_boundaries() {
    let engine = Engine::new(common::config(vec![common::stub_model()])).unwrap();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    let first = "Dr. Smith went home after a day that was long enough to fill a sentence of well over one hundred and twenty characters in all. ";
    let text = format!("{first}Another sentence follows.");
    stream.add_text(&text).unwrap();
    stream.force_generate().unwrap();
    let chunks = stream.collect_audio().unwrap();
    assert_eq!(chunks.iter().map(|chunk| chunk.source.clone()).collect::<Vec<_>>(), [0..first.len(), first.len()..text.len()]);
    engine.stop().unwrap();
}

#[test]
fn model_settings_are_merged_before_request_overrides() {
    let mut model = common::stub_model();
    model.settings = serde_json::json!({"characters_per_call": 2});
    let engine = Engine::new(common::config(vec![model])).unwrap();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("first").unwrap();
    stream.force_generate().unwrap();
    assert_eq!(stream.collect_audio().unwrap().len(), 3);

    let params = StreamParams { model: serde_json::json!({"characters_per_call": 5}), ..engine.stream_params() };
    let overridden = engine.create_stream("stub", "default", params).unwrap();
    overridden.add_text("first").unwrap();
    overridden.force_generate().unwrap();
    assert_eq!(overridden.collect_audio().unwrap().len(), 1);
    engine.stop().unwrap();
}

#[test]
fn stream_control_is_owned_by_rust() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    assert!(stream.get_audio().unwrap().is_empty());
    stream.add_text("state").unwrap();
    stream.try_generate().unwrap();
    stream.force_generate().unwrap();
    assert_eq!(stream.collect_audio().unwrap().len(), 1);
    stream.close().unwrap();
    assert!(stream.try_generate().is_err());
    engine.stop().unwrap();
}

#[test]
fn unloading_fails_queued_streams_instead_of_leaving_them_waiting() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("queued").unwrap();

    engine.unload_model("stub", Duration::ZERO).unwrap();

    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || tx.send(stream.recv()).unwrap());
    let result = rx.recv_timeout(Duration::from_millis(100)).expect("unload must wake the stream");
    assert_eq!(result.unwrap_err().to_string(), "model unloaded: stub");
    assert!(engine.get_model_ids().unwrap().is_empty());
    engine.stop().unwrap();
}

#[test]
fn whitespace_appends_are_kept_and_do_not_hold_a_finished_stream_open() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    for text in ["Hello", " ", "world."] {
        stream.add_text(text).unwrap();
    }
    stream.force_generate().unwrap();
    assert_eq!(stream.collect_audio().unwrap()[0].source, 0..12);

    let (tx, rx) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        stream.add_text("\n\n").unwrap();
        stream.finish().unwrap();
        tx.send(stream.collect_audio().unwrap().len()).unwrap();
        stream.close().unwrap();
    });
    assert_eq!(rx.recv_timeout(Duration::from_secs(2)).expect("trailing whitespace must not keep the stream open"), 0);
    worker.join().unwrap();
    engine.stop().unwrap();
}
