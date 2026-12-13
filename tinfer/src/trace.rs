//! What the server measures of its work and logs: every stream when it closes, with how long
//! its audio took from the server's side, and every few seconds a busy model loop.

use std::time::{Duration, Instant};

use crossbeam_channel::{SendError, Sender};
use tracing::Span;

use crate::Error;
use crate::engine::{Capture, Delivery};
use crate::log::leave;
use crate::metrics::METRICS;

fn millis(from: Instant, to: Option<Instant>) -> Option<u64> {
    to.map(|to| to.duration_since(from).as_millis() as u64)
}

/// A number with `digits` after its point, as a log line holds it.
pub(crate) fn rounded(number: f64, digits: i32) -> f64 {
    (number * 10f64.powi(digits)).round() / 10f64.powi(digits)
}

/// A stream's way out of the engine. It measures what passes and logs it when the stream is
/// dropped, so every stream is logged however it stops.
pub(crate) struct Outlet {
    tx: Sender<Delivery>,
    id: u64,
    /// The span every line of the stream is written in.
    span: Span,
    sample_rate: u32,
    /// Streams the model served when this one opened, itself among them.
    streams: usize,
    created: Instant,
    /// Bytes of text given, and when the first came: latencies count from there.
    chars: usize,
    heard: Option<Instant>,
    first_audio: Option<Instant>,
    /// When a listener who plays the audio as it comes runs out of it.
    dry: Option<Instant>,
    /// How long that listener waited for audio after the first.
    stalled: Duration,
    chunks: usize,
    audio: Duration,
    ended: Option<(Instant, String)>,
    /// Keeps what passes for the cache, until the stream ends short of its audio.
    pub capture: Option<Capture>,
    /// The stream's audio came from the cache, not from a model.
    pub cached: bool,
}

impl Outlet {
    pub fn new(tx: Sender<Delivery>, id: u64, span: Span, sample_rate: u32, streams: usize) -> Self {
        METRICS.open_streams.inc();
        Self {
            tx,
            id,
            span,
            sample_rate,
            streams,
            created: Instant::now(),
            chars: 0,
            heard: None,
            first_audio: None,
            dry: None,
            stalled: Duration::ZERO,
            chunks: 0,
            audio: Duration::ZERO,
            ended: None,
            capture: None,
            cached: false,
        }
    }

    /// Notes text given to the stream.
    pub fn heard(&mut self, bytes: usize) {
        self.chars += bytes;
        self.heard.get_or_insert_with(Instant::now);
    }

    pub fn send(&mut self, delivery: Delivery) -> Result<(), SendError<Delivery>> {
        let now = Instant::now();
        if self.capture.as_mut().is_some_and(|capture| !capture.note(&delivery)) {
            self.capture = None;
        }
        match &delivery {
            Delivery::Chunk(chunk) => {
                let length = Duration::from_secs_f64(chunk.audio.len() as f64 / f64::from(self.sample_rate));
                self.first_audio.get_or_insert(now);
                let dry = self.dry.unwrap_or(now);
                self.stalled += now.saturating_duration_since(dry);
                self.dry = Some(dry.max(now) + length);
                self.chunks += 1;
                self.audio += length;
            }
            Delivery::End(finished) => self.ended = Some((now, if *finished { "done" } else { "flushed" }.to_owned())),
            // A client that leaves once it has the end cancels a stream that is already done.
            Delivery::Error(_) if self.ended.as_ref().is_some_and(|(_, outcome)| outcome == "done") => {}
            // A caller that stops a stream, as a phone call does when it is spoken over, is no failure.
            Delivery::Error(Error::Cancelled) => self.ended = Some((now, "cancelled".to_owned())),
            Delivery::Error(error) => self.ended = Some((now, format!("{error:?}"))),
            Delivery::Mark { .. } | Delivery::Break { .. } | Delivery::Flushed(_) => {}
        }
        self.tx.send(delivery)
    }
}

impl Drop for Outlet {
    fn drop(&mut self) {
        let heard = self.heard.unwrap_or(self.created);
        let (ended, outcome) = self.ended.clone().map_or((None, "closed".to_owned()), |(at, outcome)| (Some(at), outcome));
        let took = ended.map_or(Duration::ZERO, |at| at.duration_since(heard));
        let speed = if took.is_zero() { 0.0 } else { self.audio.as_secs_f64() / took.as_secs_f64() };
        let _entered = self.span.enter();
        METRICS.open_streams.dec();
        // An error's text would make a series of its own for every message.
        let failed = !matches!(outcome.as_str(), "done" | "flushed" | "closed" | "cancelled");
        METRICS.streams.with_label_values(&[if failed { "error" } else { outcome.as_str() }]).inc();
        METRICS.audio_ms.inc_by(self.audio.as_millis() as u64);
        METRICS.stalled.observe(self.stalled.as_secs_f64());
        if let Some(first) = self.first_audio {
            let waited = first.duration_since(heard).as_secs_f64();
            let source = if self.cached { "cached" } else { "generated" };
            METRICS.first_audio.with_label_values(&[source]).observe(waited);
            if !self.cached {
                METRICS.first_audio_peak.note(waited);
            }
        }
        if failed {
            tracing::error!(error.message = outcome, tts.audio_s = rounded(self.audio.as_secs_f64(), 2), "Stream failed");
        }
        tracing::info!(
            tts.concurrent_streams = self.streams,
            tts.text_bytes = self.chars,
            tts.wait_ms = millis(self.created, self.heard),
            tts.first_audio_ms = millis(heard, self.first_audio),
            tts.total_ms = millis(heard, ended),
            tts.audio_s = rounded(self.audio.as_secs_f64(), 2),
            tts.speed = rounded(speed, 1),
            tts.chunks = self.chunks,
            tts.stalled_ms = self.stalled.as_millis() as u64,
            tts.outcome = outcome,
            "Stream finished"
        );
        leave(self.id);
    }
}

/// How often a busy loop reports.
const PULSE: Duration = Duration::from_secs(5);

/// A serving loop's load, logged every few seconds while it works: how many turns it took and
/// the slowest, the most streams it had generating and waiting for a place, and where a turn's
/// time went on average.
pub(crate) struct Pulse {
    name: &'static str,
    since: Instant,
    turns: u32,
    slowest: Duration,
    active: usize,
    waiting: usize,
    spent: Spent,
}

/// Where a loop's time went: queueing its next steps, waiting for the steps before them, and
/// waiting for first audio to be decoded.
#[derive(Clone, Copy, Default)]
pub(crate) struct Spent {
    pub queue: Duration,
    pub steps: Duration,
    pub first_audio: Duration,
}

impl Pulse {
    pub fn new(name: &'static str) -> Self {
        Self { name, since: Instant::now(), turns: 0, slowest: Duration::ZERO, active: 0, waiting: 0, spent: Spent::default() }
    }

    /// Notes that the loop has nothing to do, so its gauges do not keep its last turn's load.
    pub fn rest(&self) {
        METRICS.generating.set(0);
        METRICS.waiting.set(0);
    }

    /// Notes a turn that took `took` with `active` streams generating and `waiting` queued.
    pub fn turn(&mut self, took: Duration, active: usize, waiting: usize, spent: Spent) {
        // A loop that rested starts a fresh period, so the rest is not counted as load.
        if self.turns == 0 {
            self.since = Instant::now() - took;
        }
        self.turns += 1;
        METRICS.turn.observe(took.as_secs_f64());
        METRICS.generating.set(active as i64);
        METRICS.waiting.set(waiting as i64);
        self.slowest = self.slowest.max(took);
        self.active = self.active.max(active);
        self.waiting = self.waiting.max(waiting);
        self.spent.queue += spent.queue;
        self.spent.steps += spent.steps;
        self.spent.first_audio += spent.first_audio;
        let mean = |total: Duration| total.as_secs_f64() * 1000.0 / f64::from(self.turns);
        let period = self.since.elapsed();
        if period >= PULSE {
            tracing::info!(
                tts.model = self.name,
                tts.turns_per_s = rounded(f64::from(self.turns) / period.as_secs_f64(), 0),
                tts.slowest_turn_ms = rounded(self.slowest.as_secs_f64() * 1000.0, 1),
                tts.most_generating = self.active,
                tts.most_waiting = self.waiting,
                tts.queue_ms = rounded(mean(self.spent.queue), 1),
                tts.steps_ms = rounded(mean(self.spent.steps), 1),
                tts.first_audio_ms = rounded(mean(self.spent.first_audio), 1),
                "Model load"
            );
            *self = Self::new(self.name);
        }
    }
}
