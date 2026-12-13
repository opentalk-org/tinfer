//! Prometheus metrics, served on their own port so that a scraper needs no access to the
//! speech endpoints.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::http::header::CONTENT_TYPE;
use axum::routing::get;
use prometheus::{
    Gauge, Histogram, HistogramVec, IntCounter, IntCounterVec, IntGauge, TextEncoder, gather, register_gauge, register_histogram, register_histogram_vec, register_int_counter, register_int_counter_vec,
    register_int_gauge,
};

/// Bounds for times a listener waits on: a first chunk is due within tens of milliseconds
/// and a gap of a second is heard.
const WAITS: [f64; 12] = [0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0];
/// Bounds for a stream's first audio, close enough together below half a second that a
/// quantile read from them is good to a few tens of milliseconds.
const FIRST_AUDIO: [f64; 20] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0];
/// Bounds for a serving loop's turn, which lasts a few milliseconds.
const TURNS: [f64; 10] = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.1, 0.25, 1.0];

/// How far back the largest value of a `Peak` is looked for. A scraper that reads at least
/// this often sees every value, so the largest of its readings over any time is exact.
const PEAK_WINDOW: Duration = Duration::from_secs(120);

/// The largest of the values noted in the last while, which a histogram cannot tell: it
/// knows only which bounds a value fell between.
#[derive(Default)]
pub(crate) struct Peak {
    /// Values that may yet be the largest, each smaller than the one before it.
    recent: Mutex<VecDeque<(Instant, f64)>>,
}

impl Peak {
    pub fn note(&self, value: f64) {
        let mut recent = self.recent.lock().expect("peak lock poisoned");
        while recent.back().is_some_and(|(_, last)| *last <= value) {
            recent.pop_back();
        }
        recent.push_back((Instant::now(), value));
    }

    /// The largest value of the window, or zero when it had none.
    fn largest(&self) -> f64 {
        let mut recent = self.recent.lock().expect("peak lock poisoned");
        while recent.front().is_some_and(|(at, _)| at.elapsed() > PEAK_WINDOW) {
            recent.pop_front();
        }
        recent.front().map_or(0.0, |(_, value)| *value)
    }
}

pub(crate) struct Metrics {
    pub open_streams: IntGauge,
    /// Streams that ended, by how: done, flushed, closed, cancelled or error.
    pub streams: IntCounterVec,
    /// By where the audio came from: `generated` by a model or `cached`, which takes no time
    /// and would hide how long a listener waits for a model.
    pub first_audio: HistogramVec,
    /// The first audio of the streams a model generated; read into `first_audio_max` at a scrape.
    pub first_audio_peak: Peak,
    first_audio_max: Gauge,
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
    /// Whole requests looked up in the speech cache, by whether their audio was there.
    pub speech_cache_lookups: IntCounterVec,
    pub speech_cache_inserts: IntCounter,
    pub speech_cache_evictions: IntCounter,
    pub speech_cache_bytes: IntGauge,
}

pub(crate) static METRICS: LazyLock<Metrics> = LazyLock::new(|| Metrics {
    open_streams: register_int_gauge!("tinfer_open_streams", "Streams open now").expect("metric registers once"),
    streams: register_int_counter_vec!("tinfer_streams_total", "Streams that ended, by outcome", &["outcome"]).expect("metric registers once"),
    first_audio: register_histogram_vec!("tinfer_first_audio_seconds", "From a stream's first text to its first audio, by source", &["source"], FIRST_AUDIO.to_vec())
        .expect("metric registers once"),
    first_audio_peak: Peak::default(),
    first_audio_max: register_gauge!("tinfer_first_audio_max_seconds", "Longest first audio of a generated stream in the last two minutes")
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
    speech_cache_lookups: register_int_counter_vec!("tinfer_speech_cache_lookups_total", "Whole requests looked up in the speech cache, by outcome", &["outcome"])
        .expect("metric registers once"),
    speech_cache_inserts: register_int_counter!("tinfer_speech_cache_inserts_total", "Requests whose audio the speech cache took").expect("metric registers once"),
    speech_cache_evictions: register_int_counter!("tinfer_speech_cache_evictions_total", "Speech cache entries dropped to stay within its memory")
        .expect("metric registers once"),
    speech_cache_bytes: register_int_gauge!("tinfer_speech_cache_bytes", "Memory the speech cache's entries take").expect("metric registers once"),
});

async fn scrape() -> ([(axum::http::HeaderName, &'static str); 1], String) {
    METRICS.first_audio_max.set(METRICS.first_audio_peak.largest());
    let body = TextEncoder::new().encode_to_string(&gather()).expect("metric families encode as text");
    ([(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], body)
}

#[cfg(test)]
mod tests {
    use super::Peak;

    #[test]
    fn a_peak_is_the_largest_value_noted_in_any_order() {
        let peak = Peak::default();
        assert_eq!(peak.largest(), 0.0);
        for value in [0.2, 0.9, 0.4, 0.1] {
            peak.note(value);
        }
        assert_eq!(peak.largest(), 0.9);
        assert_eq!(peak.recent.lock().unwrap().len(), 3);
    }
}

/// Serves `/metrics` on `address` for as long as the process runs.
pub async fn serve(address: SocketAddr) -> std::io::Result<()> {
    LazyLock::force(&METRICS);
    let listener = tokio::net::TcpListener::bind(address).await?;
    tokio::spawn(async move { axum::serve(listener, Router::new().route("/metrics", get(scrape))).await });
    Ok(())
}
