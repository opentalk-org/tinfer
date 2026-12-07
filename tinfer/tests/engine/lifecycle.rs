use std::time::Duration;

use tinfer::{Engine, InstanceState};

use crate::common;

fn engine() -> Engine {
    Engine::new(common::config(vec![common::stub_model()])).unwrap()
}

#[test]
fn unload_waits_for_active_streams_to_finish() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("draining").unwrap();
    stream.finish().unwrap();
    let unloader = engine.clone();
    let unload = std::thread::spawn(move || unloader.unload_model("stub", Duration::from_secs(5)));

    assert!(!stream.collect_audio().unwrap().is_empty());
    stream.close().unwrap();
    unload.join().unwrap().unwrap();
    assert!(engine.instances().unwrap().is_empty());
    engine.stop().unwrap();
}

#[test]
fn drain_timeout_fails_streams_that_outlive_it() {
    let engine = engine();
    let stream = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    stream.add_text("never finished").unwrap();

    engine.unload_model("stub", Duration::from_millis(20)).unwrap();

    assert_eq!(stream.recv().unwrap_err().to_string(), "model unloaded: stub");
    engine.stop().unwrap();
}

#[test]
fn reload_serves_new_streams_while_old_ones_drain() {
    let engine = engine();
    let old = engine.create_stream("stub", "default", engine.stream_params()).unwrap();
    old.add_text("old").unwrap();
    let reloader = engine.clone();
    let reload = std::thread::spawn(move || reloader.reload_model(common::stub_model(), Duration::from_secs(5)));
    while !engine.instances().unwrap().iter().any(|instance| instance.state == InstanceState::Draining) {
        std::thread::yield_now();
    }

    let new = engine.start_stream("stub", "default", "new", engine.stream_params()).unwrap();
    assert!(!new.collect_audio().unwrap().is_empty());
    new.close().unwrap();
    old.finish().unwrap();
    assert!(!old.collect_audio().unwrap().is_empty());
    old.close().unwrap();

    reload.join().unwrap().unwrap();
    let instances = engine.instances().unwrap();
    assert_eq!(instances.len(), 1);
    assert_eq!(instances[0].state, InstanceState::Ready);
    engine.stop().unwrap();
}

#[test]
fn loading_a_served_id_is_rejected_and_unknown_ids_fail() {
    let engine = engine();
    assert!(engine.load_model(common::stub_model()).unwrap_err().to_string().contains("already loaded"));
    assert!(engine.unload_model("missing", Duration::ZERO).is_err());
    let mut other = common::stub_model();
    other.id = "other".into();
    engine.load_model(other).unwrap();
    assert_eq!(engine.get_model_ids().unwrap().len(), 2);
    engine.stop().unwrap();
}
