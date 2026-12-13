use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;

use reqwest::{Client, StatusCode};
use serde_json::Value;
use tinfer::markup::{Control, Event, Input, Source};
use tinfer::server::AdminServer;
use tinfer::{AdminSettings, AsyncEngine, AudioChunk, CacheFilter, CacheSettings, Engine, Error, StreamEvent};

use crate::common;

fn engine(max_bytes: usize) -> Engine {
    let mut config = common::config(vec![common::stub_model()]);
    config.cache = CacheSettings { enabled: true, max_bytes };
    Engine::new(config).unwrap()
}

/// Sends a whole request and reads the stream to its end.
fn speak(engine: &Engine, voice: &str, inputs: Vec<Input>) -> Vec<StreamEvent> {
    let stream = engine.create_stream("stub", voice, engine.stream_params()).unwrap();
    stream.complete(inputs).unwrap();
    let mut events = Vec::new();
    loop {
        let event = stream.recv_event().unwrap();
        let finished = event == StreamEvent::End { finished: true };
        events.push(event);
        if finished {
            stream.close().unwrap();
            return events;
        }
    }
}

fn say(engine: &Engine, text: &str) -> Vec<StreamEvent> {
    speak(engine, "default", vec![Input::Text(text.into())])
}

/// Events with their audio as the 16-bit samples every output is made of.
fn quantized(events: Vec<StreamEvent>) -> Vec<(StreamEvent, Vec<i16>)> {
    let split = |event| match event {
        StreamEvent::Audio(chunk) => {
            let samples = chunk.audio.iter().map(|sample| (sample.clamp(-1.0, 1.0) * 32_767.0) as i16).collect();
            (StreamEvent::Audio(AudioChunk { audio: Vec::new(), ..chunk }), samples)
        }
        event => (event, Vec::new()),
    };
    events.into_iter().map(split).collect()
}

fn texts(engine: &Engine) -> Vec<String> {
    engine.cache().unwrap().entries.into_iter().map(|entry| entry.text).collect()
}

#[test]
fn a_request_is_kept_the_second_time_and_answered_from_then_on() {
    let engine = engine(1 << 20);
    let request = || {
        vec![
            Input::Text("first. ".into()),
            Input::Event(Event::Mark("middle".into())),
            Input::Event(Event::Break { time: Some(Duration::from_millis(50)) }),
            Input::Open(Control::Voice(Source::Name("quiet".into()))),
            Input::Text("second.".into()),
            Input::Close,
        ]
    };

    speak(&engine, "default", request());
    assert!(engine.cache().unwrap().entries.is_empty());

    let rendered = speak(&engine, "default", request());
    let status = engine.cache().unwrap();
    assert_eq!(status.entries.len(), 1);
    assert_eq!(status.entries[0].hits, 0);
    assert_eq!(status.entries[0].text, "first. second.");
    assert_eq!(status.entries[0].model, "stub");
    assert_eq!(status.entries[0].voice, "default");
    assert_eq!(status.bytes, status.entries[0].bytes);

    let answered = speak(&engine, "default", request());
    assert!(answered.iter().any(|event| matches!(event, StreamEvent::Mark { name, .. } if name == "middle")));
    assert_eq!(quantized(answered), quantized(rendered));
    assert_eq!(engine.cache().unwrap().entries[0].hits, 1);
    engine.stop().unwrap();
}

#[test]
fn requests_that_differ_in_voice_or_settings_are_other_entries() {
    let engine = engine(1 << 20);
    for _ in 0..2 {
        say(&engine, "same text");
        speak(&engine, "quiet", vec![Input::Text("same text".into())]);
    }
    let params = || tinfer::StreamParams { model: serde_json::json!({"characters_per_call": 2}), ..engine.stream_params() };
    for _ in 0..2 {
        let stream = engine.create_stream("stub", "default", params()).unwrap();
        stream.complete(vec![Input::Text("same text".into())]).unwrap();
        stream.collect_audio().unwrap();
        stream.close().unwrap();
    }

    let entries = engine.cache().unwrap().entries;
    assert_eq!(entries.len(), 3);
    assert!(entries.iter().all(|entry| entry.hits == 0));
    engine.stop().unwrap();
}

#[test]
fn text_that_arrives_in_parts_is_not_cached() {
    let engine = engine(1 << 20);
    for _ in 0..3 {
        let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
        stream.add_text("in parts").unwrap();
        stream.complete(Vec::new()).unwrap();
        stream.collect_audio().unwrap();
        stream.close().unwrap();
        engine.generate_full("stub", "default", "in parts", engine.stream_params()).unwrap();
    }
    assert!(engine.cache().unwrap().entries.is_empty());
    engine.stop().unwrap();
}

#[test]
fn the_least_recently_used_entry_goes_first() {
    let measure = engine(1 << 20);
    say(&measure, "aaa");
    say(&measure, "aaa");
    let one = measure.cache().unwrap().bytes;
    measure.stop().unwrap();

    let engine = engine(2 * one + one / 2);
    for text in ["aaa", "aaa", "bbb", "bbb", "aaa", "ccc", "ccc"] {
        say(&engine, text);
    }
    assert_eq!(texts(&engine), ["ccc", "aaa"]);
    let status = engine.cache().unwrap();
    assert_eq!(status.bytes, 2 * one);
    assert!(status.bytes <= status.max_bytes);
    engine.stop().unwrap();
}

#[test]
fn a_removed_entry_is_rendered_and_kept_again() {
    let engine = engine(1 << 20);
    say(&engine, "again");
    say(&engine, "again");
    let id = engine.cache().unwrap().entries[0].id;

    engine.remove_cached(id).unwrap();
    assert!(engine.cache().unwrap().entries.is_empty());
    assert!(matches!(engine.remove_cached(id), Err(Error::Catalog(_))));

    say(&engine, "again");
    let entries = engine.cache().unwrap().entries;
    assert_eq!(entries.len(), 1);
    assert_eq!((entries[0].id, entries[0].hits), (id, 0));
    engine.stop().unwrap();
}

#[test]
fn entries_are_dropped_by_model_and_by_voice() {
    let engine = engine(1 << 20);
    let turn = || vec![Input::Open(Control::Voice(Source::Name("quiet".into()))), Input::Text("a turn".into()), Input::Close];
    for _ in 0..2 {
        say(&engine, "default voice");
        speak(&engine, "quiet", vec![Input::Text("quiet voice".into())]);
        speak(&engine, "default", turn());
    }
    assert_eq!(engine.cache().unwrap().entries.len(), 3);

    assert_eq!(engine.purge_cache(CacheFilter { model: Some("other".into()), voice: None }).unwrap(), 0);
    assert_eq!(engine.purge_cache(CacheFilter { model: Some("stub".into()), voice: Some("quiet".into()) }).unwrap(), 2);
    assert_eq!(texts(&engine), ["default voice"]);
    assert_eq!(engine.purge_cache(CacheFilter::default()).unwrap(), 1);
    assert!(engine.cache().unwrap().entries.is_empty());
    engine.stop().unwrap();
}

#[test]
fn a_reloaded_model_starts_with_nothing_cached() {
    let engine = engine(1 << 20);
    say(&engine, "before");
    say(&engine, "before");
    assert_eq!(engine.cache().unwrap().entries.len(), 1);

    engine.reload_model(common::stub_model(), Duration::from_secs(1)).unwrap();
    assert!(engine.cache().unwrap().entries.is_empty());

    say(&engine, "before");
    assert!(engine.cache().unwrap().entries.is_empty());
    say(&engine, "before");
    assert_eq!(engine.cache().unwrap().entries[0].hits, 0);
    engine.stop().unwrap();
}

#[test]
fn a_disabled_cache_keeps_nothing_and_says_so() {
    let engine = Engine::new(common::config(vec![common::stub_model()])).unwrap();
    say(&engine, "off");
    say(&engine, "off");
    assert!(matches!(engine.cache(), Err(Error::Validation(_))));
    assert_eq!(engine.purge_cache(CacheFilter::default()).unwrap(), 0);
    engine.stop().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn admin_endpoints_list_and_drop_entries() {
    let engine = engine(1 << 20);
    for text in ["one", "one", "two", "two", "two"] {
        say(&engine, text);
    }
    let settings = AdminSettings { enabled: true, address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0), drain_timeout_ms: 1_000 };
    let server = AdminServer::new(AsyncEngine::new(engine.clone()), settings);
    let address = server.start().await.unwrap();
    let client = Client::new();
    let url = |path: &str| format!("http://{address}{path}");

    let listed = client.get(url("/admin/cache")).send().await.unwrap().json::<Value>().await.unwrap();
    assert_eq!(listed["max_bytes"], 1 << 20);
    assert_eq!(listed["entries"].as_array().unwrap().len(), 2);
    let entry = &listed["entries"][0];
    assert_eq!((&entry["text"], &entry["model"], &entry["voice"], &entry["hits"]), (&"two".into(), &"stub".into(), &"default".into(), &1.into()));
    assert!(entry["audio_seconds"].as_f64().unwrap() > 0.0);

    let id = entry["id"].as_str().unwrap();
    assert_eq!(client.delete(url(&format!("/admin/cache/{id}"))).send().await.unwrap().status(), StatusCode::NO_CONTENT);
    assert_eq!(client.delete(url(&format!("/admin/cache/{id}"))).send().await.unwrap().status(), StatusCode::NOT_FOUND);
    assert_eq!(client.delete(url("/admin/cache/nothex")).send().await.unwrap().status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(client.delete(url("/admin/cache?speaker=x")).send().await.unwrap().status(), StatusCode::UNPROCESSABLE_ENTITY);

    let purged = client.delete(url("/admin/cache?model=stub&voice=default")).send().await.unwrap().json::<Value>().await.unwrap();
    assert_eq!(purged["removed"], 1);
    let listed = client.get(url("/admin/cache")).send().await.unwrap().json::<Value>().await.unwrap();
    assert_eq!((&listed["entries"], &listed["bytes"]), (&serde_json::json!([]), &0.into()));

    server.stop().await;
    engine.stop().unwrap();
}
