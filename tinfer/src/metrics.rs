//! Prometheus metrics, served on their own port so that a scraper needs no access to the
//! speech endpoints.

use std::net::SocketAddr;
use std::sync::LazyLock;

use axum::Router;
use axum::http::header::CONTENT_TYPE;
use axum::routing::get;
use prometheus::{
    Histogram, IntCounter, IntCounterVec, IntGauge, TextEncoder, gather, register_histogram, register_int_counter, register_int_counter_vec,
    register_int_gauge,
};

/// Bounds for times a listener waits on: a first chunk is due within tens of milliseconds
/// and a gap of a second is heard.
const WAITS: [f64; 12] = [0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0];
/// Bounds for a serving loop's turn, which lasts a few milliseconds.
const TURNS: [f64; 10] = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.1, 0.25, 1.0];

pub(crate) struct Metrics {
    pub open_streams: IntGauge,
    /// Streams that ended, by how: done, flushed, closed, cancelled or error.
    pub streams: IntCounterVec,
    pub first_audio: Histogram,
    /// Time a stream's listener ran out of audio while more was to come.
    pub stalled: Histogram,
    pub audio_ms: IntCounter,
    pub refused: IntCounterVec,
    pub takes: IntCounter,
    pub suspect_takes: IntCounterVec,
    pub turn: Histogram,
    pub generating: IntGauge,
    pub waiting: IntGauge,
    pub cache_pages: IntGauge,
    pub cache_free_pages: IntGauge,
    /// Takes a serving loop stopped for want of cache: paused until pages came, or cut.
    pub cache_waits: IntCounterVec,
}

pub(crate) static METRICS: LazyLock<Metrics> = LazyLock::new(|| Metrics {
    open_streams: register_int_gauge!("tinfer_open_streams", "Streams open now").expect("metric registers once"),
    streams: register_int_counter_vec!("tinfer_streams_total", "Streams that ended, by outcome", &["outcome"]).expect("metric registers once"),
    first_audio: register_histogram!("tinfer_first_audio_seconds", "From a stream's first text to its first audio", WAITS.to_vec())
        .expect("metric registers once"),
    stalled: register_histogram!("tinfer_stalled_seconds", "Time a stream's listener was out of audio", WAITS.to_vec())
        .expect("metric registers once"),
    audio_ms: register_int_counter!("tinfer_audio_milliseconds_total", "Audio rendered").expect("metric registers once"),
    refused: register_int_counter_vec!("tinfer_requests_refused_total", "Requests refused before a stream opened, by gRPC status", &["code"])
        .expect("metric registers once"),
    takes: register_int_counter!("tinfer_takes_total", "Takes a model finished").expect("metric registers once"),
    suspect_takes: register_int_counter_vec!("tinfer_suspect_takes_total", "Finished takes that look wrong, by what", &["flag"])
        .expect("metric registers once"),
    turn: register_histogram!("tinfer_turn_seconds", "One turn of a model's serving loop", TURNS.to_vec()).expect("metric registers once"),
    generating: register_int_gauge!("tinfer_generating", "Takes a serving loop is generating").expect("metric registers once"),
    waiting: register_int_gauge!("tinfer_waiting", "Units waiting for a place in a serving loop").expect("metric registers once"),
    cache_pages: register_int_gauge!("tinfer_cache_pages", "Pages of a serving loop's key and value cache").expect("metric registers once"),
    cache_free_pages: register_int_gauge!("tinfer_cache_free_pages", "Cache pages no take or voice holds").expect("metric registers once"),
    cache_waits: register_int_counter_vec!("tinfer_cache_waits_total", "Takes stopped for want of cache pages, by outcome", &["outcome"])
        .expect("metric registers once"),
});

async fn scrape() -> ([(axum::http::HeaderName, &'static str); 1], String) {
    let body = TextEncoder::new().encode_to_string(&gather()).expect("metric families encode as text");
    ([(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], body)
}

/// Serves `/metrics` on `address` for as long as the process runs.
pub async fn serve(address: SocketAddr) -> std::io::Result<()> {
    LazyLock::force(&METRICS);
    let listener = tokio::net::TcpListener::bind(address).await?;
    tokio::spawn(async move { axum::serve(listener, Router::new().route("/metrics", get(scrape))).await });
    Ok(())
}
